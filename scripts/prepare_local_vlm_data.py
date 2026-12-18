"""Build a paper-isolated, citation-checked SFT corpus for the workbench answer contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

from research_agent.evidence import normalize
from research_agent.multimodal import render_page
from research_agent.retrieval import rank_chunks, tokenize
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput
from research_agent.visual_answer import _bind_claims

SPLITS = ("train", "dev", "test")
CAPTION = re.compile(r"(?im)^\s*(Figure|Fig\.?|Table)\s*(\d+[a-z]?)\s*[:.]\s*(.+)")
FIGURE = re.compile(r"(Figure|Fig\.?|Table)[\s_-]*(\d+[a-z]?)", re.I)
PAPER = re.compile(r"\d{4}\.\d{4,5}(?:v[0-9]+)?\Z")
SEED = "local-vlm-20261202"
INSUFFICIENT = {"status": "insufficient", "claims": []}
REVIEW_REASON = {
    "supported": "所引证据支持该陈述。",
    "contradicted": "陈述与所引证据相冲突。",
    "insufficient": "所引证据没有提供该陈述所需的信息。",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def paper_key(paper):
    return re.sub(r"v[0-9]+$", "", paper)


def stable_key(value):
    return digest(f"{SEED}\0{value}".encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def passages(source):
    return [source["text"], *(entry["quote"] for entry in source.get("text_evidence", []))]


def shorten_passage(text, support, limit):
    if len(text) <= limit:
        return text
    # Match the same whitespace-normalized bytes that the product can bind.
    compact = normalize(text)
    spans = [(compact.find(q), len(q)) for q in support if q and q in compact]
    if not spans:
        return text[:limit]
    start = min(pos for pos, _ in spans)
    end = max(pos + length for pos, length in spans)
    return compact[max(0, start - 80) : max(end + 80, start + limit - 80)]


def compact_sources(sources, output):
    refs = [ref for claim in output["claims"] for ref in claim.get("references", []) if ref.get("quote")]
    compact = []
    for source in sources:
        quotes = [normalize(ref["quote"]) for ref in refs if ref["source_id"] == source["source_id"]]
        source = dict(source)
        source["text"] = shorten_passage(source["text"], quotes, 800)
        entries = [
            {**entry, "quote": shorten_passage(entry["quote"], quotes, 540)}
            for entry in source.get("text_evidence", [])
        ]
        if entries:
            source["text_evidence"] = entries
        compact.append(source)
    return compact


def qasper_rows(root, split, audit):
    for row in jsonl(root / f"{split}.jsonl"):
        messages = row["messages"]
        payload = json.loads(messages[1]["content"])["data"]
        target = json.loads(messages[-1]["content"])
        sources = payload["sources"]
        # Evaluation uses the original frozen evidence. Training trims distractors and checks all quotes again.
        if split == "train":
            candidate = compact_sources(sources, target)
            if validate_answer(target, candidate, []):
                sources = candidate
        if not validate_answer(target, sources, []):
            audit["qasper_invalid"] += 1
            continue
        yield {
            "id": f"qasper:{row['question_id']}",
            "paper_id": paper_key(row["paper_id"]),
            "origin": "qasper",
            "task": "answer",
            "answer_type": row["answer_type"],
            "payload": {"question": payload["question"], "sources": sources, "history": []},
            "images": {},
            "target": target,
        }


def validate_answer(target, sources, images):
    output = VisualAnswerOutput.model_validate(target)
    accepted, _, _, rejected = _bind_claims(output, sources, images)
    if output.status == "insufficient":
        return not output.claims
    return bool(accepted) and not rejected and len(accepted) == len(output.claims)


def figure_key(name):
    match = FIGURE.search(str(name))
    if not match:
        return None
    kind, number = match.groups()
    return ("table" if kind.lower() == "table" else "figure", number.casefold())


def caption_words(text):
    return {word for word in tokenize(text)[:36] if len(word) >= 3}


def figure_pages(page_text):
    detections = {}
    for page, text in enumerate(page_text, 1):
        for match in CAPTION.finditer(text):
            key = figure_key(match.group(0))
            # Match beyond the first line because research PDF captions usually wrap.
            prefix = normalize(text[match.start(3) : match.start(3) + 360])
            detections.setdefault(key, []).append((page, prefix))
    return detections


def match_page(detections, name, caption):
    key = figure_key(name)
    if key is None:
        return None
    candidates = detections.get(key, [])
    expected = caption_words(caption)
    if not candidates or len(expected) < 3:
        return None
    by_page = {}
    for page, prefix in candidates:
        words = caption_words(prefix)
        overlap = len(words & expected) / min(len(expected), 18)
        if page not in by_page or overlap > by_page[page][0]:
            by_page[page] = overlap, prefix
    ranking = sorted(by_page.items(), key=lambda item: (-item[1][0], item[0]))
    page, (score, prefix) = ranking[0]
    if score < 0.50 or (len(ranking) > 1 and score - ranking[1][1][0] < 0.15):
        return None
    return page, key, prefix


def annotation_rows(record, dataset):
    if dataset != "testB":
        figures = record.get("all_figures", {})
        for item in record.get("qa", []):
            name = item.get("reference")
            if isinstance(name, str) and name in figures:
                yield item.get("question"), item.get("answer"), name, figures[name].get("caption", "")
        return

    figures = record.get("all_figures_tables", {})
    for question, answer, refs in zip(
        record.get("question", []), record.get("composition", []), record.get("referred_figures_tables", [])
    ):
        if not isinstance(refs, list) or len(refs) != 1 or refs[0] not in figures:
            continue
        info = figures[refs[0]]
        caption = info.get("caption", "") if isinstance(info, dict) else info
        yield question, answer, refs[0], caption


def store_image(root, paper, page, pdf):
    raw = render_page(pdf, page)
    sha = digest(raw)
    rel = f"images/{paper}-{page}-{sha[:12]}.png"
    path = root / rel
    if not path.exists():
        path.write_bytes(raw)
    return rel, sha, raw


def visual_answer_row(row_id, paper, question, answer, sources, images, gold_id, origin, **extra):
    target = {
        "status": "answerable",
        "claims": [{"text": answer, "references": [{"source_id": gold_id, "quote": ""}]}],
    }
    return {
        "id": row_id,
        "paper_id": paper_key(paper),
        "origin": origin,
        "task": "answer",
        "payload": {"question": question, "sources": sources, "history": []},
        "images": images,
        "target": target,
        **extra,
    }


def remap_sources(sources, images):
    renamed = {}
    for index, source in enumerate(sources, 1):
        renamed[source["source_id"]] = f"P{index}"
    return (
        [{**source, "source_id": renamed[source["source_id"]]} for source in sources],
        {renamed[source["source_id"]]: images[source["source_id"]] for source in sources},
        renamed,
    )


def visual_rows(item, metadata, pdf_dir, output, audit):
    paper, dataset = item["paper_id"], item["dataset"]
    if not PAPER.fullmatch(paper):
        raise ValueError(f"Invalid public arXiv identifier: {paper}")
    path = pdf_dir / f"{paper}.pdf"
    if not path.is_file():
        audit[f"{dataset}:missing_pdf"] += 1
        return []
    pdf = path.read_bytes()
    sha = digest(pdf)
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        page_text = [page.get_text() for page in doc]
        title = normalize(str(metadata.get("title") or doc.metadata.get("title") or paper))[:220]
    if len(page_text) < 2:
        audit[f"{dataset}:single_page"] += 1
        return []
    detected = figure_pages(page_text)
    source_pages = [
        {"id": str(i), "document_id": paper, "locator": f"第 {i} 页", "title": "", "text": normalize(text)}
        for i, text in enumerate(page_text, 1)
    ]
    image_cache = {}
    rows = []
    observed_figures = set()
    native = list(annotation_rows(metadata, dataset))
    # Prefer factual, shorter targets. Stable paper/figure ordering prevents repeated near-identical questions.
    native.sort(key=lambda item: stable_key(str(item[0])))
    max_native = 3 if dataset == "train" else 2
    for question, answer, name, caption in native:
        if not isinstance(question, str) or not isinstance(answer, str) or not isinstance(caption, str):
            continue
        question, answer = normalize(question), normalize(answer)
        if not 12 <= len(question) <= 360 or not 1 <= len(answer) <= 320:
            continue
        if re.search(
            r"\b(?:cannot determine|not enough information|impossible to determine)\b", answer, re.I
        ):
            continue
        if figure_key(name) in observed_figures:
            continue
        match = match_page(detected, name, caption)
        if match is None:
            continue
        gold, key, prefix = match
        ranked = [int(candidate["id"]) for candidate in rank_chunks(question, source_pages, limit=4)]
        candidates = [p for p in ranked if p != gold]
        if not candidates:
            candidates = [p for p in range(1, len(page_text) + 1) if p != gold]
        row_id = f"spiqa-{dataset}:{paper}:{stable_key(question)[:16]}"
        take = (1 + int(stable_key(row_id)[0], 16) % 2) if dataset == "train" else 2
        numbers = sorted([gold, *candidates[:take]], key=lambda p: stable_key(f"{row_id}:{p}"))
        sources, images, image_bytes = [], {}, []
        gold_id = f"P{numbers.index(gold) + 1}"
        for index, number in enumerate(numbers, 1):
            if number not in image_cache:
                image_cache[number] = store_image(output, paper, number, pdf)
            rel, image_sha, raw = image_cache[number]
            sid = f"P{index}"
            images[sid] = rel
            image_bytes.append((sid, raw))
            sources.append(
                {
                    "source_id": sid,
                    "kind": "page_image",
                    "document_id": paper,
                    "page_number": number,
                    "title": title,
                    "locator": f"第 {number} 页",
                    "source_scope": "PDF 原页及文字层",
                    "text": source_pages[number - 1]["text"][:1500],
                    "pdf_sha256": sha,
                    "image_sha256": image_sha,
                }
            )
        if any(len(raw) > 4 * 1024 * 1024 for _, raw in image_bytes):
            audit[f"{dataset}:image_size"] += 1
            continue
        evidence = {
            "figure": name,
            "caption": caption,
            "page": gold,
            "gold_in_bm25_top4": gold in ranked,
            "page_selection": "caption alignment plus same-paper BM25 distractors",
            "pdf_url": item["url"],
        }
        row = visual_answer_row(
            row_id, paper, question, answer, sources, images, gold_id, f"spiqa-{dataset}", evidence=evidence
        )
        if not validate_answer(row["target"], sources, image_bytes):
            audit[f"{dataset}:invalid"] += 1
            continue
        rows.append(row)
        observed_figures.add(key)
        # Controlled refusal pair. Restrict it to questions that explicitly name this particular figure/table.
        matched_ids = {figure_key(match.group(0)) for match in FIGURE.finditer(question)}
        if matched_ids == {key} and not any(
            key in {figure_key(m.group(0)) for m in FIGURE.finditer(page_text[n - 1])}
            for n in numbers
            if n != gold
        ):
            other, other_images, _ = remap_sources([s for s in sources if s["source_id"] != gold_id], images)
            rows.append(
                {
                    **row,
                    "id": row_id + ":missing-page",
                    "origin": "spiqa-missing-page",
                    "payload": {"question": question, "sources": other, "history": []},
                    "images": other_images,
                    "target": INSUFFICIENT,
                }
            )
        # Chinese question about an authentic caption. The target is copied directly from the original page.
        if dataset != "testB" and len(observed_figures) == 1 and prefix:
            first = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", prefix, maxsplit=1)[0].strip()
            if 12 <= len(first) <= 170:
                kind, number = key
                noun = "表" if kind == "table" else "图"
                zh = f"这篇论文的{noun} {number} 的图注以哪一句开头？请保留英文原文。"
                # Preserve actual page images. Withholding the extracted layer makes this a visual reading item.
                rows.append(
                    visual_answer_row(
                        row_id + ":zh-caption",
                        paper,
                        zh,
                        first,
                        [{**s, "text": ""} for s in sources],
                        images,
                        gold_id,
                        "pdf-zh-caption",
                        evidence=evidence,
                    )
                )
        if len(observed_figures) == max_native:
            break
    if not rows:
        audit[f"{dataset}:no_unique_caption_alignment"] += 1
    return rows


def other_paper_pairs(rows):
    """Match the question and its paper title to a different paper on the same broad topic."""
    positives = [
        row
        for row in rows
        if row["origin"] in {"spiqa-train", "spiqa-dev", "spiqa-testA", "spiqa-testB"}
        and row["target"]["status"] == "answerable"
    ]
    first_by_paper = {row["paper_id"]: row for row in positives}
    title_words = {
        pid: set(tokenize(row["payload"]["sources"][0]["title"])) for pid, row in first_by_paper.items()
    }
    pairs = []
    for row in positives:
        if int(stable_key(row["id"])[0], 16) % 4:
            continue
        pid = row["paper_id"]
        title = row["payload"]["sources"][0]["title"]
        if len(title) < 10:
            continue
        candidates = [
            other
            for other in first_by_paper
            if pid != other
            and title_words[pid] != title_words[other]
            and first_by_paper[other]["payload"]["sources"][0]["title"].casefold() not in title.casefold()
        ]
        if not candidates:
            continue
        near = max(
            candidates, key=lambda other: (len(title_words[pid] & title_words[other]), stable_key(other))
        )
        distractor = first_by_paper[near]
        question = f"In the scientific paper “{title}”: {row['payload']['question']}"
        positive = {
            **row,
            "id": row["id"] + ":named-paper",
            "origin": "spiqa-named-paper",
            "payload": {**row["payload"], "question": question},
        }
        negative = {
            **row,
            "id": positive["id"] + ":missing-page",
            "origin": "spiqa-other-paper",
            "payload": {**distractor["payload"], "question": question},
            "images": distractor["images"],
            "target": INSUFFICIENT,
            "distractor_paper_id": near,
        }
        pairs.extend([positive, negative])
    return pairs


def review_rows(rows):
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        claims = row["target"]["claims"]
        if not claims:
            continue
        if int(stable_key(row["id"])[0], 16) % 2 == 0:
            sids = {ref["source_id"] for claim in claims for ref in claim["references"]}
            yield make_review(row, claims, sids, "supported", "review-positive")
        if negative := by_id.get(row["id"] + ":missing-page"):
            sids = {source["source_id"] for source in negative["payload"]["sources"]}
            yield make_review(negative, claims, sids, "insufficient", "review-missing")
        if row["origin"].startswith("spiqa-") and len(claims) == 1:
            text = claims[0]["text"].strip()
            numeric = re.fullmatch(r"([0-9]{1,6}(?:\.[0-9]+)?)(%?)", text)
            if numeric:
                value, percent = numeric.groups()
                delta = 2 if "." not in value else 0.13
                if percent and float(value) + delta > 100:
                    delta = -delta
                changed = f"{float(value) + delta:g}{percent}"
                sids = {ref["source_id"] for ref in claims[0]["references"]}
                yield make_review(
                    row, [{**claims[0], "text": changed}], sids, "contradicted", "review-numeric"
                )
        if row.get("answer_type") == "yes_no" and len(claims) == 1:
            text = claims[0]["text"].strip().rstrip(".。").casefold()
            inverse = {"yes": "No", "no": "Yes", "是": "否", "否": "是"}.get(text)
            if inverse:
                sids = {ref["source_id"] for ref in claims[0]["references"]}
                yield make_review(
                    row, [{**claims[0], "text": inverse}], sids, "contradicted", "review-flipped"
                )


def make_review(row, claims, sids, status, suffix):
    sources = [s for s in row["payload"]["sources"] if s["source_id"] in sids]
    target = {
        "verdicts": [
            {"claim_index": index, "status": status, "reason": REVIEW_REASON[status]}
            for index in range(len(claims))
        ]
    }
    VisualAnswerReviewOutput.model_validate(target)
    return {
        "id": row["id"] + ":" + suffix,
        "paper_id": row["paper_id"],
        "origin": suffix,
        "task": "review",
        "payload": {
            "question": row["payload"]["question"],
            "sources": sources,
            "answer_claims": [
                {
                    "claim_index": index,
                    "text": claim["text"],
                    "source_ids": sorted({r["source_id"] for r in claim["references"]})
                    if status != "insufficient"
                    else sorted(sids),
                }
                for index, claim in enumerate(claims)
            ],
        },
        "images": {sid: path for sid, path in row["images"].items() if sid in sids},
        "target": target,
    }


def write_split(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=file)
    return {
        "rows": len(rows),
        "papers": len({row["paper_id"] for row in rows}),
        "tasks": Counter(row["task"] for row in rows),
        "origins": Counter(row["origin"] for row in rows),
        "answer_status": Counter(row["target"]["status"] for row in rows if row["task"] == "answer"),
        "sha256": digest(path.read_bytes()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qasper", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "images").mkdir()
    audit = Counter()
    qasper = {split: list(qasper_rows(args.qasper, split, audit)) for split in SPLITS}
    used = {row["paper_id"] for rows in qasper.values() for row in rows}
    plan = read_json(args.inputs / "pdf-plan.json")
    sets = {"train": "train", "dev": "val", "testA": "testA", "testB": "testB"}
    manifest = {
        "seed": SEED,
        "label_sources": {
            "text": "QASPER v0.3 project PDF evidence",
            "visual": "google/spiqa@1774b71511f029b82089a069d75328f25fbf0705 with caption-to-original-PDF-page alignment",
            "pdf_zh_caption": "automatically authored question with answer taken from the actual original-page text",
            "no_evidence": "QASPER official insufficient plus explicit figure missing-page and cross-paper pairs",
            "review": "supported from the gold answer plus controlled opposite/missing-evidence examples",
        },
        "plan_sha256": digest((args.inputs / "pdf-plan.json").read_bytes()),
        "splits": {},
    }
    for dataset, filename in sets.items():
        path = args.inputs / f"SPIQA_{filename}.json"
        metadata = read_json(path)
        split = dataset if dataset in ("train", "dev") else "test"
        for item in plan:
            if item["dataset"] != dataset:
                continue
            paper = paper_key(item["paper_id"])
            if paper in used:
                audit[f"{dataset}:duplicate_paper"] += 1
                continue
            used.add(paper)
            record = metadata.get(item["paper_id"])
            if record is None:
                audit[f"{dataset}:missing_annotation"] += 1
                continue
            qasper[split].extend(visual_rows(item, record, args.inputs / "pdfs", args.out, audit))
    paper_sets = {k: {row["paper_id"] for row in rows} for k, rows in qasper.items()}
    for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        if paper_sets[left] & paper_sets[right]:
            raise ValueError(f"The same canonical paper appears in {left} and {right}")
    for split, rows in qasper.items():
        rows = [*rows, *other_paper_pairs(rows)]
        combined = sorted([*rows, *review_rows(rows)], key=lambda row: stable_key(row["id"]))
        if len({row["id"] for row in combined}) != len(combined):
            raise ValueError(f"Duplicate row ID in {split}")
        manifest["splits"][split] = write_split(args.out / f"{split}.jsonl", combined)
    manifest["audit"] = audit
    manifest["unique_pngs"] = len(list((args.out / "images").glob("*.png")))
    manifest["paper_split_overlap"] = 0
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
