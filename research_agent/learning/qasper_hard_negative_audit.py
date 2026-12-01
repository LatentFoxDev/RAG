"""Training-only BM25 hard-negative preparation and label-risk audit.

Unjudged passages remain weak negatives; no relevance labels are invented.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from research_agent.retrieval import feature_rows, normalize_text


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def refs(row):
    return {
        p
        for group in row["paragraph_reference_alternatives"]
        for alternative in group["paragraph_alternatives"]
        for p in alternative
    }


def neighbor(paragraph, known):
    m = re.fullmatch(r"(.+:s\d+:p)(\d+)", paragraph)
    if not m:
        raise ValueError(f"Unexpected paragraph identity: {paragraph}")
    return any(f"{m[1]}{int(m[2]) + delta}" in known for delta in (-1, 1) if int(m[2]) + delta >= 0)


def assess(query, chunks, other_refs):
    known = refs(query)
    # Anchor may exist when highlight mappings are incomplete.
    known.update(x["chunk"]["paragraph_id"] for x in query["positive_candidates"])
    scores, _ = feature_rows(query["query"], chunks)
    ranked = sorted(
        ((float(score), c) for score, c in zip(scores, chunks, strict=True) if score > 0),
        key=lambda x: (-x[0], x[1]["id"]),
    )
    weak_id = query["original_random_weak_negative"]["id"]
    weak_text = normalize_text(query["original_random_weak_negative"]["text"])
    positive_texts = {normalize_text(x["chunk"]["text"]) for x in query["positive_candidates"]}
    annotated = lambda c: c["paragraph_id"] in known  # noqa: E731
    adjacent = lambda c: neighbor(c["paragraph_id"], known)  # noqa: E731
    cross = lambda c: c["paragraph_id"] in other_refs  # noqa: E731
    eligible = [
        (score, c)
        for score, c in ranked
        if not annotated(c)
        and not adjacent(c)
        and not cross(c)
        and c["id"] != weak_id
        and normalize_text(c["text"]) != weak_text
        and normalize_text(c["text"]) not in positive_texts
    ]
    top = [c for _, c in ranked[:20]]
    weak = next(c for c in chunks if c["id"] == weak_id)
    return (
        ranked,
        eligible,
        {
            "top20_own_reference": sum(annotated(c) for c in top),
            "top20_adjacent_reference": sum(adjacent(c) for c in top),
            "top20_other_question_reference": sum(cross(c) for c in top),
            "weak_own_reference": annotated(weak),
            "weak_adjacent_reference": adjacent(weak),
            "weak_other_question_reference": cross(weak),
        },
    )


def prepare(plan, corpus, bundle_summary, plan_manifest, out):
    manifest = json.loads(plan_manifest.read_text(encoding="utf-8"))
    summary = json.loads(bundle_summary.read_text(encoding="utf-8"))
    if summary["split"] != "train" or sha(plan) != manifest["plan_sha256"]:
        raise ValueError("Not the frozen train plan")
    if sha(corpus) != summary["artifact_sha256"]["corpus.jsonl"]:
        raise ValueError("Corpus hash mismatch")
    qs, cs = rows(plan), rows(corpus)
    if len({q["query_id"] for q in qs}) != len(qs) or any(q["split"] != "train" for q in qs):
        raise ValueError("Plan contains non-train or duplicate questions")
    if len({c["id"] for c in cs}) != len(cs):
        raise ValueError("Duplicate corpus ID")
    by_paper, by_ref = defaultdict(list), defaultdict(dict)
    for c in cs:
        by_paper[c["document_id"]].append(c)
    for q in qs:
        own = refs(q) | {x["chunk"]["paragraph_id"] for x in q["positive_candidates"]}
        by_ref[q["paper_id"]][q["query_id"]] = own
    output, stats = [], Counter()
    for q in sorted(qs, key=lambda x: x["query_id"]):
        paper = q["paper_id"]
        others = set().union(*(v for k, v in by_ref[paper].items() if k != q["query_id"]))
        ranked, eligible, flags = assess(q, by_paper[paper], others)
        stats["questions"] += 1
        stats["questions_with_positive_bm25"] += bool(ranked)
        stats["questions_with_eligible_hard"] += bool(eligible)
        for key, value in flags.items():
            stats[key + ("_pairs" if key.startswith("top20") else "_questions")] += value
            if key.startswith("top20"):
                stats[key + "_questions"] += bool(value)
        if not eligible:
            continue
        score, chosen = eligible[0]
        weak = q["original_random_weak_negative"]
        output.append(
            {
                "query_id": q["query_id"],
                "paper_id": paper,
                "weak_negative": {
                    "id": weak["id"],
                    "title": weak["title"],
                    "text": weak["text"],
                    "paragraph_id": weak["metadata"]["paragraph_id"],
                },
                "hard_negative": {k: chosen[k] for k in ("id", "title", "text", "paragraph_id")},
                "audit": {
                    "bm25_score": score,
                    "rank_among_positive_scores": next(
                        i for i, (_, c) in enumerate(ranked, 1) if c["id"] == chosen["id"]
                    ),
                    "other_question_reference_is_not_label_for_current_query": True,
                    **flags,
                },
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    target = out / "hard-negative-pairs.jsonl"
    with target.open("x", encoding="utf-8", newline="\n") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {
        "scope": "frozen QASPER train-plan papers only; no model training",
        "counts": dict(stats),
        "source_sha256": {
            "plan": sha(plan),
            "corpus": sha(corpus),
            "bundle_summary": sha(bundle_summary),
            "plan_manifest": sha(plan_manifest),
        },
        "output_sha256": sha(target),
        "implementation_sha256": sha(Path(__file__)),
        "policy": {
            "ranking": "project lexical BM25 over same paper, positive scores only, score descending then id",
            "excluded": "own annotated/anchor paragraph, adjacent same-section paragraph, other training question reference paragraph, original weak chunk and exact normalized duplicates of weak or known positive text",
        },
        "limitations": [
            "unjudged does not mean irrelevant",
            "other-question evidence is a conservative risk flag, not a target-query relevance label",
            "paragraph neighbors are only heuristic",
            "no human review or model-token truncation audit",
            "matching a hard negative may change the subset of questions, so all arms must use the same subset",
        ],
    }
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "corpus", "bundle-summary", "plan-manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.plan, a.corpus, a.bundle_summary, a.plan_manifest, a.output)


if __name__ == "__main__":
    main()
