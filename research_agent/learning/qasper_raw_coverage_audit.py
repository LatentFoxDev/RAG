"""Independently recheck saved QASPER coverage against original paper annotations.

This is a post-hoc integrity audit, not an independent evaluation set or model run.
It never uses labels to construct, alter, or choose retrieval results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def flat_with_offsets(text):
    """Collapse whitespace like QASPER's exact paragraph match, retaining offsets."""
    chars, offsets, whitespace = [], [], False
    for index, char in enumerate(text):
        if char.isspace():
            whitespace = bool(chars)
        else:
            if whitespace:
                chars.append(" ")
                offsets.append(index - 1)
            chars.append(char)
            offsets.append(index)
            whitespace = False
    return "".join(chars), offsets


def norm(text):
    return " ".join(text.split())


def fully_covered(text, spans, start=0, end=None):
    """Check every non-whitespace character using an explicit coverage bitmap."""
    end = len(text) if end is None else end
    if not (0 <= start <= end <= len(text)):
        raise ValueError("invalid source span")
    visible = bytearray(end - start)
    for left, right in spans:
        if not (0 <= left <= right <= len(text)):
            raise ValueError("invalid selected chunk offset")
        left, right = max(start, left), min(end, right)
        if left < right:
            visible[left - start : right - start] = b"\x01" * (right - left)
    return all(char.isspace() or visible[pos] for pos, char in enumerate(text[start:end]))


def occurrences(text, needle):
    haystack, offsets = flat_with_offsets(text)
    target = norm(needle)
    if not target:
        return []
    found, cursor = [], 0
    while (at := haystack.find(target, cursor)) >= 0:
        found.append((offsets[at], offsets[at + len(target) - 1] + 1))
        cursor = at + 1
    return found


def rebuild_raw_references(paper_id, paper, qa):
    paragraphs = {}
    by_text = defaultdict(list)
    for si, section in enumerate(paper["full_text"]):
        for pi, text in enumerate(section["paragraphs"]):
            pid = f"{paper_id}:s{si}:p{pi}"
            paragraphs[pid] = text
            if norm(text):
                by_text[norm(text)].append(pid)
    states = {record["answer"]["unanswerable"] for record in qa["answers"]}
    if not states or any(type(x) is not bool for x in states):
        raise ValueError("invalid answerability annotation")
    refs = []
    for index, record in enumerate(qa["answers"]):
        answer = record["answer"]
        evidence = list(dict.fromkeys(norm(e) for e in answer.get("evidence", [])))
        if (
            answer["unanswerable"]
            or not evidence
            or any(not e or e.startswith("FLOAT SELECTED") or e not in by_text for e in evidence)
        ):
            continue
        groups = [by_text[e] for e in evidence]
        refs.append((index, groups, answer.get("highlighted_evidence", [])))
    return paragraphs, refs, len(states) > 1


def raw_scores(paragraphs, refs, selected):
    spans = defaultdict(list)
    for chunk in selected:
        pid = chunk["paragraph_id"]
        if pid not in paragraphs or paragraphs[pid][chunk["start"] : chunk["end"]] != chunk["text"]:
            raise ValueError("selected chunk does not match raw source")
        spans[pid].append((chunk["start"], chunk["end"]))
    covered = {pid for pid, positions in spans.items() if fully_covered(paragraphs[pid], positions)}
    fractions = [
        sum(any(pid in covered for pid in group) for group in groups) / len(groups) for _, groups, _ in refs
    ]
    highlights = []
    for _, groups, raw_highlights in refs:
        if not isinstance(raw_highlights, list) or any(not isinstance(v, str) for v in raw_highlights):
            raise ValueError("invalid highlighted evidence")
        targets = list(dict.fromkeys(norm(v) for v in raw_highlights))
        possible = sorted({pid for group in groups for pid in group})
        matches = [
            [(pid, left, right) for pid in possible for left, right in occurrences(paragraphs[pid], target)]
            for target in targets
        ]
        if not targets or any(not target for target in targets) or any(not group for group in matches):
            continue
        highlights.append(
            all(
                any(fully_covered(paragraphs[pid], spans[pid], left, right) for pid, left, right in group)
                for group in matches
            )
        )
    return {
        "paragraph_complete": any(v == 1.0 for v in fractions),
        "best_reference_fraction": max(fractions, default=None),
        "highlight_eligible": bool(highlights),
        "highlight_complete": any(highlights),
    }


def audit(dataset, bundle, evaluation):
    dataset_bytes = dataset.read_bytes()
    dataset_sha = hashlib.sha256(dataset_bytes).hexdigest()
    bundle_summary = json.loads((bundle / "summary.json").read_text(encoding="utf-8"))
    if dataset_sha != bundle_summary["dataset_sha256"]:
        raise ValueError("raw dataset differs from the dataset used to construct the bundle")
    source = json.loads(dataset_bytes)
    chunks = {}
    for line in (bundle / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in chunks:
            raise ValueError("duplicate chunk")
        chunks[row["id"]] = row
    queries = {}
    for pid, paper in source.items():
        for qa in paper["qas"]:
            qid = qa["question_id"]
            if qid in queries:
                raise ValueError("duplicate original question")
            queries[qid] = (pid, paper, qa)
    raw = (evaluation / "per-query.jsonl").read_bytes()
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != summary["per_query_sha256"]:
        raise ValueError("evaluation SHA mismatch")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    if len(rows) != summary["questions"] or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("evaluation count or unique question mismatch")
    counts = {
        "questions": len(rows),
        "paragraph_complete": 0,
        "highlight_eligible": 0,
        "highlight_complete": 0,
        "mismatches": [],
    }
    for row in rows:
        pid, paper, qa = queries[row["query_id"]]
        if pid != row["paper_id"]:
            raise ValueError("question mapped to wrong paper")
        paragraphs, refs, disagreement = rebuild_raw_references(pid, paper, qa)
        if not refs or disagreement:
            raise ValueError("saved eligible question is ineligible according to raw annotations")
        for mode in ("rrf", "reranked"):
            selected = [chunks[cid] for cid in row[mode]["selected_ids"]]
            if any(chunk["document_id"] != pid for chunk in selected):
                raise ValueError("selected chunk crosses paper boundary")
            scores = raw_scores(paragraphs, refs, selected)
            saved = row[mode]
            checks = {
                "paragraph_complete": saved["context"]["complete_any"],
                "best_reference_fraction": saved["context"]["best_reference_fraction"],
                "highlight_eligible": row["highlight_eligible"],
                "highlight_complete": saved["highlight"]["complete_any"] if saved["highlight"] else False,
            }
            if scores != checks:
                counts["mismatches"].append(
                    {"query_id": row["query_id"], "mode": mode, "raw": scores, "saved": checks}
                )
            if mode == "reranked":
                counts["paragraph_complete"] += scores["paragraph_complete"]
                counts["highlight_eligible"] += scores["highlight_eligible"]
                counts["highlight_complete"] += scores["highlight_complete"]
    counts["dataset_sha256"] = dataset_sha
    counts["per_query_sha256"] = summary["per_query_sha256"]
    counts["limitation"] = (
        "Recomputes saved selections only; not unlabelled relevance, answers, or independence."
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "bundle", "evaluation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.bundle, args.evaluation)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    if result["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
