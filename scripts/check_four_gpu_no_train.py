"""Four-GPU NCCL, DDP-forward and validation checks; never train or backpropagate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_agent.learning.cross_encoder_epoch_study import METRIC, make_evaluator
from research_agent.learning.data import load_examples, split_examples
from research_agent.learning.distributed_study import barrier, setup_cuda, shutdown
from research_agent.learning.epoch_validation import QasperEvidenceValidator
from research_agent.learning.qasper_rerank import read_json
from research_agent.learning.synchronized_ce_trainer import make_synchronized_trainer_class


def main() -> None:
    parser = argparse.ArgumentParser(description="仅检查四卡通信和前向推理，不训练")
    for name in (
        "data",
        "model",
        "bundle",
        "dataset-dir",
        "reference",
        "tokenizer-json",
        "old-smoke",
        "scratch",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainingArguments, losses
    from torch.nn.parallel import DistributedDataParallel

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("此检查要求四个 GPU 进程")
    if args.scratch.exists():
        raise ValueError("检查目录已存在，不覆盖")
    barrier()
    value = torch.tensor([rank + 1.0], device=f"cuda:{local}")
    dist.all_reduce(value)
    if float(value.item()) != 10.0:
        raise RuntimeError("四卡 NCCL 求和不一致")
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=512,
        device=f"cuda:{local}",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    wrapped = DistributedDataParallel(model.model, device_ids=[local], broadcast_buffers=False)
    encoded = model.tokenizer(
        ["What does the experiment report?", "What was measured?"],
        ["The experiment reports an improvement.", "An evaluation metric was measured."],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    encoded = {key: item.to(f"cuda:{local}") for key, item in encoded.items()}
    with torch.inference_mode():
        logits = wrapped(**encoded).logits
    if not bool(torch.isfinite(logits).all()) or any(p.grad is not None for p in model.model.parameters()):
        raise RuntimeError("四卡 DDP 前向输出异常或产生梯度")
    del wrapped
    validator = QasperEvidenceValidator(
        args.bundle, args.dataset_dir, args.reference, args.tokenizer_json, sample=8
    )
    qasper = validator.evaluate(model, batch_size=2)
    previous = read_json(args.old_smoke / "summary.json")
    old_p, old_h = previous["paragraph"]["methods"]["ce_top8"], previous["highlight"]["methods"]["ce_top8"]
    if (
        qasper["paragraph_eligible"] != previous["paragraph"]["eligible"]
        or qasper["paragraph_complete_count"] != old_p["complete_count"]
        or not math.isclose(
            qasper["paragraph_mean_fraction"], old_p["mean_best_reference_fraction"], abs_tol=1e-12
        )
        or qasper["highlight_eligible"] != previous["highlight"]["eligible"]
        or qasper["highlight_complete_count"] != old_h["complete_count"]
    ):
        raise ValueError("四卡分片验证与单卡验证结果不一致")
    parts = split_examples(load_examples(args.data), seed=42)
    positive = next(row for row in parts["val"] if row.label > 0)
    negative = next(row for row in parts["val"] if row.label == 0 and row.query_id == positive.query_id)
    rows = [positive, negative]
    data = Dataset.from_dict(
        {
            "query": [r.query for r in rows],
            "passage": [r.title + "\n" + r.text for r in rows],
            "label": [float(r.label > 0) for r in rows],
        }
    )

    class EvaluatorFixture:
        def evaluate(self, received_model, batch_size):
            assert received_model is model and batch_size == 2
            return {**qasper, "partial_debug_only": False}

    settings = CrossEncoderTrainingArguments(
        output_dir=str(args.scratch),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        save_only_model=True,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="qasper_paragraph_complete_rate",
        greater_is_better=True,
        report_to=[],
    )
    trainer = make_synchronized_trainer_class()(
        model=model,
        args=settings,
        train_dataset=data,
        eval_dataset=data,
        loss=losses.BinaryCrossEntropyLoss(model),
        evaluator=make_evaluator(EvaluatorFixture(), rows, 2),
    )
    if str(trainer.accelerator.state.distributed_type) != "DistributedType.MULTI_GPU":
        raise RuntimeError("训练器没有识别多 GPU 分布式模式")
    metrics = trainer.evaluate()
    if METRIC not in metrics or not math.isclose(
        metrics[METRIC], qasper["paragraph_complete_rate"], abs_tol=1e-12
    ):
        raise RuntimeError("训练器的四卡验证指标不一致")
    prepared = trainer.accelerator.prepare_model(model)
    if not isinstance(prepared, DistributedDataParallel):
        raise RuntimeError("训练器没有将完整 CrossEncoder 包装为 DDP 模型")
    with torch.inference_mode():
        prepared_logits = prepared(**encoded).logits
    if not bool(torch.isfinite(prepared_logits).all()):
        raise RuntimeError("训练器包装后的多卡模型前向输出异常")
    if any(p.grad is not None for p in model.model.parameters()):
        raise RuntimeError("评估意外产生梯度")
    if rank == 0:
        print(
            json.dumps(
                {
                    "workers": world,
                    "visible_gpus": torch.cuda.device_count(),
                    "nccl_allreduce": True,
                    "ddp_forward": True,
                    "trainer_ddp_model_forward": True,
                    "synchronized_loss_and_replica_hash_checked": True,
                    "same_qasper_as_single_gpu": True,
                    "trainer_multi_gpu_evaluation": True,
                    "training_performed": False,
                    "backward_performed": False,
                    "optimizer_step_performed": False,
                }
            ),
            flush=True,
        )
    barrier()
    shutdown()


if __name__ == "__main__":
    main()
