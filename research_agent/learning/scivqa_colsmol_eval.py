"""Compare a local ColSmol multi-vector retriever on the fixed SciVQA subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_adapter(model, adapter_dir):
    from safetensors.torch import load_file

    dense = load_file(str(adapter_dir / "1_Dense" / "model.safetensors"))
    dense_state = model[1].state_dict()
    if set(dense) != set(dense_state):
        raise ValueError("ColSmol 投影层参数不匹配")
    dense_error = max(
        float((dense_state[k].detach().cpu().float() - dense[k].float()).abs().max()) for k in dense
    )
    if dense_error > 0.001:
        raise ValueError("ColSmol 投影层与权重不一致")
    actual = model[0].auto_model.state_dict()
    expected = load_file(str(adapter_dir / "adapter_model.safetensors"))
    max_error = 0.0
    for key, tensor in expected.items():
        prefix = "base_model.model.model."
        if not key.startswith(prefix):
            raise ValueError("不认识的 ColSmol 适配器键")
        destination = (
            key[len(prefix) :]
            .replace(".lora_A.weight", ".lora_A.default.weight")
            .replace(".lora_B.weight", ".lora_B.default.weight")
        )
        if destination not in actual:
            raise ValueError(f"ColSmol 适配器参数缺失：{destination}")
        difference = float((actual[destination].detach().cpu().float() - tensor.float()).abs().max())
        max_error = max(max_error, difference)
    if max_error > 0.001 or len(expected) != len([key for key in actual if "lora_" in key]):
        raise ValueError("ColSmol 适配器权重与加载结果不一致")
    return {
        "dense_max_abs_error": dense_error,
        "lora_max_abs_error": max_error,
        "lora_tensors": len(expected),
    }


def run(dataset, fixed_run, output, adapter_dir, base_dir):
    import torch
    import transformers
    from sentence_transformers import MultiVectorEncoder
    from sentence_transformers import __version__ as st_version

    if not torch.cuda.is_available():
        raise ValueError("此实验需要 CUDA")
    source_protocol = json.loads((fixed_run / "protocol.json").read_text(encoding="utf-8"))
    source_rows = [
        json.loads(row) for row in (fixed_run / "per-query.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    image_hashes = json.loads((fixed_run / "image-sha256.json").read_text(encoding="utf-8"))
    split = source_protocol.get("eval_split", "validation")
    if split not in {"validation", "test"}:
        raise ValueError("固定实验划分无效")
    split_path = next((dataset / "data").glob(f"{split}_*.json"))
    archive_path = dataset / "data" / f"images_{split}.zip"
    if source_protocol["sha256"][split_path.name] != digest(split_path):
        raise ValueError("验证数据与固定实验不一致")
    if source_protocol["sha256"][archive_path.name] != digest(archive_path):
        raise ValueError("图像压缩包与固定实验不一致")
    split_rows = json.loads(split_path.read_text(encoding="utf-8"))
    figures = {row["figure_id"]: row for row in split_rows if row["figure_id"] in image_hashes}
    if set(figures) != set(image_hashes) or len(source_rows) != len(
        {row["instance_id"] for row in source_rows}
    ):
        raise ValueError("固定实验的问题或图片身份不一致")
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "dataset": f"SciVQA {split}, exact same paper-disjoint figures and questions as the source run",
        "source_protocol_sha256": digest(fixed_run / "protocol.json"),
        "source_queries_sha256": digest(fixed_run / "per-query.jsonl"),
        "source_image_hashes_sha256": digest(fixed_run / "image-sha256.json"),
        "adapter": "vidore/colSmol-500M@0aaa9726104ce485884c7b8faa8a58a72d5fdbe7",
        "base": "vidore/ColSmolVLM-Instruct-500M-base@650243e9bf299a5a082841ed2907da8b0b9ce553",
        "adapter_sha256": digest(adapter_dir / "adapter_model.safetensors"),
        "projection_sha256": digest(adapter_dir / "1_Dense" / "model.safetensors"),
        "base_weights_sha256": digest(base_dir / "model.safetensors"),
        "local_adapter_config_sha256": digest(adapter_dir / "adapter_config.json"),
        "implementation_sha256": digest(Path(__file__)),
        "device": "cuda float16",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": st_version,
        "note": "frozen methods; model pretraining overlap unknown; local adapter config points to local base",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    started = time.perf_counter()
    model = MultiVectorEncoder(
        str(adapter_dir),
        device="cuda",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"dtype": torch.float16},
    )
    validation_info = check_adapter(model, adapter_dir)
    doc_ids, doc_vectors = [], []
    with zipfile.ZipFile(archive_path) as archive:
        names = {Path(name).name: name for name in archive.namelist() if not name.startswith("__MACOSX/")}
        for idx, (figure_id, item) in enumerate(sorted(figures.items()), 1):
            image = archive.read(names[item["image_file"]])
            if hashlib.sha256(image).hexdigest() != image_hashes[figure_id]:
                raise ValueError("图像与固定实验不一致")
            with Image.open(BytesIO(image)) as source:
                image_obj = source.convert("RGB")
            vector = model.encode_document([image_obj], batch_size=1, show_progress_bar=False)[0]
            if vector.ndim != 2 or vector.shape[1] != 128 or not torch.isfinite(vector).all():
                raise ValueError("ColSmol 图片向量无效")
            doc_ids.append(figure_id)
            doc_vectors.append(vector.detach().cpu().to(torch.float16))
            if idx % 25 == 0:
                print(f"ColSmol 已编码 {idx}/{len(figures)} 张图", flush=True)
    image_seconds = time.perf_counter() - started
    started = time.perf_counter()
    query_vectors = model.encode_query(
        [row["question"] for row in source_rows], batch_size=8, show_progress_bar=False
    )
    query_seconds = time.perf_counter() - started
    lengths = torch.tensor([len(vector) for vector in doc_vectors], device="cuda")
    padded = torch.nn.utils.rnn.pad_sequence(doc_vectors, batch_first=True).to("cuda")
    mask = torch.arange(padded.shape[1], device="cuda").unsqueeze(0) < lengths.unsqueeze(1)

    def maxsim(query):
        with torch.inference_mode():
            query = query.to(device="cuda", dtype=padded.dtype)
            similarities = torch.einsum("qd,bpd->bqp", query, padded)
            similarities.masked_fill_(~mask.unsqueeze(1), -torch.inf)
            return similarities.max(dim=-1).values.float().sum(dim=-1)

    # Check our padded MaxSim against the library's unpadded scoring.
    reference = model.similarity([query_vectors[0]], [item.to("cuda") for item in doc_vectors[:2]])[0]
    actual = maxsim(query_vectors[0])[:2]
    score_error = float((reference.float() - actual.float()).abs().max())
    if score_error > 0.01:
        raise ValueError("分块 MaxSim 与官方计算不一致")
    started = time.perf_counter()
    results = []
    for row, query_vector in zip(source_rows, query_vectors, strict=True):
        scores = maxsim(query_vector).cpu().numpy()
        order = sorted(range(len(doc_ids)), key=lambda index: (-float(scores[index]), doc_ids[index]))
        ranking = [doc_ids[index] for index in order]
        results.append(
            {
                **row,
                "ranks": {**row["ranks"], "colsmol": ranking.index(row["figure_id"]) + 1},
                "top5": {**row["top5"], "colsmol": ranking[:5]},
            }
        )
    rank_seconds = time.perf_counter() - started
    groups = {
        "all": results,
        "visual_question": [row for row in results if row["qa_pair_type"].endswith(" visual")],
        "nonvisual_question": [row for row in results if row["qa_pair_type"].endswith(" non-visual")],
    }
    metrics = {}
    for name, rows in groups.items():
        metrics[name] = {"questions": len(rows)}
        for method in ("caption_bm25", "visual", "rrf", "colsmol"):
            for k in (1, 5, 10):
                metrics[name][f"{method}_hit@{k}"] = sum(
                    row["ranks"][method] is not None and row["ranks"][method] <= k for row in rows
                ) / len(rows)

    def paired(comparator):
        by_paper = defaultdict(list)
        for row in results:
            ranks = row["ranks"]
            hit_new = int(ranks["colsmol"] is not None and ranks["colsmol"] <= 5)
            hit_baseline = int(ranks[comparator] is not None and ranks[comparator] <= 5)
            by_paper[row["paper_id"]].append(hit_new - hit_baseline)
        deltas = np.asarray([np.mean(values) for values in by_paper.values()])
        bootstrap = (
            np.random.default_rng(20261101)
            .choice(deltas, size=(2000, len(deltas)), replace=True)
            .mean(axis=1)
        )
        return {
            "mean": float(deltas.mean()),
            "bootstrap_95_percentile": [float(v) for v in np.quantile(bootstrap, [0.025, 0.975])],
        }

    summary = {
        "figures": len(doc_ids),
        "questions": len(results),
        "metrics": metrics,
        "paired_colsmol_minus_siglip_hit@5_by_paper": paired("visual"),
        "paired_colsmol_minus_caption_hit@5_by_paper": paired("caption_bm25"),
        "validation": {**validation_info, "maxsim_max_abs_error": score_error},
        "timing_seconds": {
            "encode_figures": image_seconds,
            "encode_questions": query_seconds,
            "score": rank_seconds,
        },
        "index_float16_mb": sum(v.numel() * v.element_size() for v in doc_vectors) / 1024**2,
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    (output / "per-query.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results),
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fixed-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.fixed_run, args.output, args.adapter_dir, args.base_dir)


if __name__ == "__main__":
    main()
