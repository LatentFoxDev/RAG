"""Ensure CrossEncoder loss invokes the model passed by distributed Trainer.

Sentence Transformers 5.2.2's generic loss-rebinding path checks
SentenceTransformer rather than CrossEncoder; the wrapped model can otherwise
be bypassed by BinaryCrossEntropyLoss during distributed training.
"""

from __future__ import annotations


def build_synchronized_trainer_class(base_trainer, bce_with_logits):
    class SynchronizedCrossEncoderTrainer(base_trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            data = dict(inputs)
            data.pop("dataset_name", None)
            features, labels = self.collect_features(data)
            if len(features) != 2 or labels is None:
                raise ValueError("二分类重排训练要求问题、文本和标签三列")
            if len(features[0]) != len(features[1]):
                raise ValueError("问题和文本批量长度不一致")
            base_model = self.accelerator.unwrap_model(self.model)
            tokens = base_model.tokenizer(
                list(zip(features[0], features[1], strict=True)),
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            device = next(model.parameters()).device
            tokens = tokens.to(device)
            labels = labels.float().to(device).view(-1)
            # IMPORTANT: `model` is Trainer's DDP-wrapped model, not base_model.
            logits = model(**tokens)[0].view(-1)
            if logits.numel() != labels.numel():
                raise ValueError("重排分数和标签批量长度不一致")
            loss = bce_with_logits(logits, labels)
            return (loss, {}) if return_outputs else loss

    return SynchronizedCrossEncoderTrainer


def make_synchronized_trainer_class():
    """Import optional training dependencies only when explicitly requested."""
    import torch.nn.functional as functional
    from sentence_transformers.cross_encoder import CrossEncoderTrainer

    return build_synchronized_trainer_class(CrossEncoderTrainer, functional.binary_cross_entropy_with_logits)


def paired_loss(logits, batch_size: int, objective: str):
    """Compare matched query-positive-negative examples without cross-question mixing."""
    import torch
    import torch.nn.functional as functional

    if objective not in {"paired_bce", "ranknet"} or batch_size < 1 or logits.numel() != 2 * batch_size:
        raise ValueError("配对重排的目标或分数数量无效")
    positive, negative = logits[:batch_size], logits[batch_size:]
    if objective == "ranknet":
        return functional.softplus(negative - positive).mean()
    targets = torch.cat((torch.ones_like(positive), torch.zeros_like(negative)))
    return functional.binary_cross_entropy_with_logits(logits, targets)


def build_paired_trainer_class(base_trainer, loss_function):
    class PairedCrossEncoderTrainer(base_trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            data = dict(inputs)
            data.pop("dataset_name", None)
            features, labels = self.collect_features(data)
            if len(features) != 3 or labels is None:
                raise ValueError("配对训练要求问题、正例、负例和标签")
            queries, positives, negatives = features
            batch_size = len(queries)
            if not batch_size or len(positives) != batch_size or len(negatives) != batch_size:
                raise ValueError("问题、正例和负例批量长度不一致")
            base_model = self.accelerator.unwrap_model(self.model)
            pairs = list(zip(queries, positives, strict=True)) + list(zip(queries, negatives, strict=True))
            tokens = base_model.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt")
            tokens = tokens.to(next(model.parameters()).device)
            # Always invoke Trainer's DDP-wrapped model so gradients synchronize.
            logits = model(**tokens)[0].view(-1)
            if logits.numel() != 2 * batch_size:
                raise ValueError("配对重排分数数量不一致")
            loss = loss_function(logits, batch_size)
            return (loss, {}) if return_outputs else loss

    return PairedCrossEncoderTrainer


def make_paired_trainer_class(objective: str):
    from sentence_transformers.cross_encoder import CrossEncoderTrainer

    if objective not in {"paired_bce", "ranknet"}:
        raise ValueError("未知的配对训练目标")
    return build_paired_trainer_class(
        CrossEncoderTrainer, lambda logits, size: paired_loss(logits, size, objective)
    )
