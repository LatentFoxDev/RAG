"""Build paired replay and evidence-selection examples from frozen training labels."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.prepare_local_vlm_data import digest, jsonl, stable_key, write_split


def build_rows(prior, expanded):
    groups = defaultdict(list)
    for row in [*prior, *expanded]:
        if row["task"] != "answer" or row["id"].endswith(":budget-replay"):
            continue
        if len(row["payload"]["sources"]) >= 2:
            groups[(row["target"]["status"], bool(row["images"]))].append(row)
    control, routed = [], []
    for (status, visual), rows in sorted(groups.items()):
        by_paper = defaultdict(list)
        for row in sorted(rows, key=lambda value: stable_key("route-study/" + value["id"])):
            by_paper[row["paper_id"]].append(row)
        mixed = (row for group in zip_longest(*by_paper.values()) for row in group if row is not None)
        for _, row in zip(range(64 if status == "answerable" else 52), mixed, strict=False):
            allowed = {source["source_id"] for source in row["payload"]["sources"]}
            ids = {ref["source_id"] for claim in row["target"]["claims"] for ref in claim["references"]}
            if bool(ids) != (status == "answerable") or not ids.issubset(allowed):
                raise ValueError(f"Invalid evidence label for {row['id']}")
            preferred = {**row, "id": row["id"] + ":selection-study", "origin": f"route-{status}-{visual}"}
            control.append(preferred)
            routed.append(
                {**preferred, "task": "select", "target": {"status": status, "source_ids": sorted(ids)}}
            )
    if len(control) != len({row["id"] for row in control}):
        raise ValueError("Training selection examples must have unique IDs")
    return control, routed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    excluded = {row["paper_id"] for path in args.exclude for row in jsonl(path)}
    control, routed = build_rows(list(jsonl(args.prior)), list(jsonl(args.expanded)))
    papers = {row["paper_id"] for row in routed}
    if not routed or papers & excluded:
        raise ValueError("Invalid training-paper membership")
    args.out.mkdir(parents=True, exist_ok=False)
    reference = args.out / "route-control.jsonl"
    selection = args.out / "route-select.jsonl"
    write_split(reference, control)
    write_split(selection, routed)
    manifest = args.out / "route-manifest.json"
    results = {
        "rows": len(routed),
        "papers": len(papers),
        "groups": dict(Counter(row["origin"] for row in routed)),
        "control_sha256": digest(reference.read_bytes()),
        "selection_sha256": digest(selection.read_bytes()),
        "prior_sha256": digest(args.prior.read_bytes()),
        "expanded_sha256": digest(args.expanded.read_bytes()),
    }
    manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    bundle = args.out / "route-v15.zip"
    with ZipFile(bundle, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for file in (reference, selection, manifest):
            archive.write(file, file.name)
    print(
        json.dumps(
            {**results, "archive_sha256": digest(bundle.read_bytes()), "bytes": bundle.stat().st_size},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
