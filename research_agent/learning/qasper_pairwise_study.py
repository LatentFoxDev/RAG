"""Continue a QASPER reranker with matched BCE or RankNet training on four GPUs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import shutil
import time
from pathlib import Path

from .cross_encoder_epoch_study import METRIC, check_baseline
from .data import dataset_digest, load_examples, query_groups, split_examples, split_manifest
from .distributed_study import assert_replicas_synchronized, barrier, setup_cuda, shutdown
from .epoch_validation import QasperEvidenceValidator, judged_pool_metrics
from .qasper_hybrid_ce_study import model_identity, sha256_file
from .synchronized_ce_trainer import paired_loss


def paired_rows(rows) -> list[dict]:
    output = []
    for group in query_groups(rows):
        positive = [row for row in group if row.label > 0]
        negative = [row for row in group if row.label == 0]
        if len(positive) != 1 or len(negative) != 1:
            raise ValueError("每个训练问题必须恰有一个正例与一个弱负例")
        pos, neg = positive[0], negative[0]
        if (
            pos.query != neg.query
            or pos.query_id != neg.query_id
            or (pos.metadata or {}).get("paper_id") != (neg.metadata or {}).get("paper_id")
        ):
            raise ValueError("训练正负例的问题或论文不一致")
        output.append(
            {
                "query": pos.query,
                "positive": pos.title + "\n" + pos.text,
                "negative": neg.title + "\n" + neg.text,
                "label": 1.0,
            }
        )
    return output


def train(args):
    if (
        args.epochs < 1
        or args.pair_batch_size < 1
        or args.eval_batch_size < 1
        or args.max_length < 8
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        raise ValueError("训练轮数、批量、长度或学习率无效")
    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("本比较要求四张 GPU；请使用单独的 smoke 程序验证其他配置")
    if args.output.exists() or not args.model.is_dir():
        raise ValueError("输出目录已存在或输入模型不是本地目录")
    barrier()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "checkpoints").mkdir()
    barrier()
    data_hash = dataset_digest(args.data)
    parts = split_examples(load_examples(args.data), args.seed)
    matched = {split: paired_rows(rows) for split, rows in parts.items()}
    if len(matched["train"]) % (args.pair_batch_size * world):
        raise ValueError("训练问题数不能整除全局问题批量")
    validator = QasperEvidenceValidator(args.bundle, args.dataset_dir, args.reference, args.tokenizer_json)
    baseline = check_baseline(args.baseline, validator, args.model, args.eval_batch_size, args.max_length)

    import torch
    import torch.distributed as dist
    from sentence_transformers import CrossEncoder
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DistributedSampler
    from transformers import get_linear_schedule_with_warmup, set_seed

    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(local)
    started = time.perf_counter()
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=args.max_length,
        device=f"cuda:{local}",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    baseline_pool = judged_pool_metrics(model, parts["val"], args.eval_batch_size)
    initial_digest = assert_replicas_synchronized(model)
    wrapped = DistributedDataParallel(
        model.model, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False
    )
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=args.learning_rate, weight_decay=0.0)
    sampler = DistributedSampler(
        matched["train"], num_replicas=world, rank=rank, shuffle=True, seed=args.seed
    )
    steps_per_epoch = len(matched["train"]) // (world * args.pair_batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = math.ceil(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    torch.manual_seed(args.seed + rank)
    entries, replica_checks, train_log = [], [], []
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        indices = list(sampler)
        if len(indices) % args.pair_batch_size:
            raise ValueError("单卡训练问题数不能整除批量")
        wrapped.train()
        loss_sum = 0.0
        for offset in range(0, len(indices), args.pair_batch_size):
            batch = [matched["train"][index] for index in indices[offset : offset + args.pair_batch_size]]
            inputs = [(item["query"], item["positive"]) for item in batch]
            inputs += [(item["query"], item["negative"]) for item in batch]
            tokens = model.tokenizer(
                inputs, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"
            ).to(f"cuda:{local}")
            optimizer.zero_grad(set_to_none=True)
            logits = wrapped(**tokens).logits.view(-1)
            loss = paired_loss(logits, len(batch), args.objective)
            if not math.isfinite(float(loss.detach())):
                raise ValueError("训练损失不是有限值")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach())
            step = offset // args.pair_batch_size + 1
            if rank == 0 and (step == 1 or step % 50 == 0):
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step,
                            "steps_per_epoch": steps_per_epoch,
                            "mean_loss_rank0": loss_sum / step,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        digest = assert_replicas_synchronized(model)
        if digest == (replica_checks[-1]["state_sha256"] if replica_checks else initial_digest):
            raise RuntimeError("本轮模型权重没有更新")
        replica_checks.append({"epoch": epoch, "state_sha256": digest})
        checkpoints = args.output / "checkpoints" / f"epoch-{epoch}"
        if rank == 0:
            if checkpoints.exists():
                raise ValueError("检查点目录已存在")
            model.save_pretrained(str(checkpoints), safe_serialization=True)
        barrier()
        qasper = validator.evaluate(model, args.eval_batch_size)
        pool = judged_pool_metrics(model, parts["val"], args.eval_batch_size)
        losses = [None] * world
        dist.all_gather_object(losses, loss_sum / steps_per_epoch)
        entry = {
            "epoch": float(epoch),
            "step": epoch * steps_per_epoch,
            METRIC: qasper["paragraph_complete_rate"],
            "qasper_paragraph_complete_count": qasper["paragraph_complete_count"],
            "qasper_paragraph_eligible": qasper["paragraph_eligible"],
            "qasper_highlight_complete_rate": qasper["highlight_complete_rate"],
            "qasper_internal_weak_pool": pool,
            "mean_loss_by_rank": losses,
        }
        entries.append(entry)
        train_log.append({"epoch": epoch, "mean_loss_by_rank": losses})
        if rank == 0:
            print(json.dumps({"epoch_validation": entry}, ensure_ascii=False), flush=True)
        barrier()
    if dataset_digest(args.data) != data_hash:
        raise ValueError("训练期间数据文件发生变化")
    memories = [None] * world
    dist.all_gather_object(memories, torch.cuda.max_memory_allocated(local))
    if rank != 0:
        barrier()
        shutdown()
        return None
    if len(entries) != args.epochs:
        raise RuntimeError("逐轮开发集验证或最佳检查点不完整")
    best = max(entries, key=lambda item: item[METRIC])
    model_path = args.output / "model"
    best_checkpoint = args.output / "checkpoints" / f"epoch-{int(best['epoch'])}"
    shutil.copytree(best_checkpoint, model_path)
    rate = float(best[METRIC])
    choose_new = rate > baseline["complete_rate"]
    report = {
        "kind": "qasper_matched_pair_continuation",
        "objective": args.objective,
        "seed": args.seed,
        "initial_model": model_identity(args.model),
        "baseline_qasper": baseline,
        "epochs": args.epochs,
        "completed_epochs": entries[-1]["epoch"],
        "gpu_workers": world,
        "queries_per_gpu_batch": args.pair_batch_size,
        "global_queries_per_batch": world * args.pair_batch_size,
        "global_query_passage_pairs_per_batch": 2 * world * args.pair_batch_size,
        "train_queries": len(matched["train"]),
        "optimizer_steps_per_epoch": steps_per_epoch,
        "warmup_steps": warmup_steps,
        "eval_batch_size": args.eval_batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "data_sha256": data_hash,
        "splits": split_manifest(parts),
        "baseline_internal_weak_pool": baseline_pool,
        "selection_metric": METRIC,
        "selection_rule": "QASPER dev complete evidence coverage; ties prefer earlier epoch and baseline",
        "best_trained_epoch": best["epoch"],
        "best_trained_qasper_complete_rate": rate,
        "best_trained_checkpoint": str(best_checkpoint.resolve()),
        "best_trained_model": str(model_path.resolve()),
        "selected_for_use": "continued_fine_tuning" if choose_new else "starting_checkpoint",
        "selected_model": str(model_path.resolve() if choose_new else args.model.resolve()),
        "validation_history": entries,
        "replica_checks": replica_checks,
        "train_log": train_log,
        "initial_replica_sha256": initial_digest,
        "peak_allocated_bytes_per_gpu": memories,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "distributed_loop": "explicit PyTorch DDP; no Trainer checkpoint or early-stopping collectives",
        "implementation_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("qasper_pairwise_study.py", "synchronized_ce_trainer.py", "epoch_validation.py")
        },
        "limitations": [
            "基于已有微调权重重新初始化优化器，是继续微调，不是恢复原优化器状态。",
            "未标注同论文片段是弱负例，可能包含有效证据。",
            "开发集用于选轮次，已观察过的内部保留集不再是未触碰数据。",
            "仅保存模型权重，不可完整恢复优化器状态。",
        ],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "sentence-transformers", "datasets")
        },
    }
    with (args.output / "training_report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    barrier()
    shutdown()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "model",
        "output",
        "bundle",
        "dataset-dir",
        "reference",
        "tokenizer-json",
        "baseline",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--objective", choices=("paired_bce", "ranknet"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--pair-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    args = parser.parse_args()
    result = train(args)
    if result:
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in ("objective", "completed_epochs", "best_trained_epoch", "selected_for_use")
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
