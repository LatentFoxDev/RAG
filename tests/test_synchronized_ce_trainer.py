from types import SimpleNamespace

import pytest

from research_agent.learning.synchronized_ce_trainer import (
    build_paired_trainer_class,
    build_synchronized_trainer_class,
)


class Values:
    def __init__(self, values):
        self.values = values

    def float(self):
        return self

    def to(self, device):
        self.device = device
        return self

    def view(self, _shape):
        return self

    def numel(self):
        return len(self.values)


class Tokens(dict):
    def to(self, device):
        self.device = device
        return self


class FakeBaseTrainer:
    def __init__(self):
        self.model = SimpleNamespace(tokenizer=self.tokenize)
        self.accelerator = SimpleNamespace(unwrap_model=lambda model: model)
        self.pairs = None

    def tokenize(self, pairs, **kwargs):
        self.pairs = pairs
        return Tokens(input_ids="fixture")

    def collect_features(self, inputs):
        return [inputs["query"], inputs["passage"]], inputs["label"]


class WrappedModel:
    def __init__(self):
        self.calls = 0

    def parameters(self):
        return iter([SimpleNamespace(device="gpu-0")])

    def __call__(self, **tokens):
        self.calls += 1
        assert tokens == {"input_ids": "fixture"}
        return [Values([0.7, -0.3])]


def test_loss_calls_the_wrapped_model_and_preserves_bce_inputs():
    received = []

    def bce(logits, labels):
        received.append((logits.values, labels.values, labels.device))
        return "loss"

    trainer = build_synchronized_trainer_class(FakeBaseTrainer, bce)()
    wrapped = WrappedModel()
    inputs = {"query": ["q1", "q2"], "passage": ["p1", "p2"], "label": Values([1, 0])}
    assert trainer.compute_loss(wrapped, inputs, return_outputs=True) == ("loss", {})
    assert wrapped.calls == 1
    assert trainer.pairs == [("q1", "p1"), ("q2", "p2")]
    assert received == [([0.7, -0.3], [1, 0], "gpu-0")]
    assert "label" in inputs


def test_loss_rejects_unmatched_text_batches():
    trainer = build_synchronized_trainer_class(FakeBaseTrainer, lambda *_: None)()
    inputs = {"query": ["q1", "q2"], "passage": ["p1"], "label": Values([1, 0])}
    with pytest.raises(ValueError, match="长度不一致"):
        trainer.compute_loss(WrappedModel(), inputs)


def test_paired_loss_uses_ddp_wrapper_and_matches_each_query():
    class PairTrainer(FakeBaseTrainer):
        def collect_features(self, inputs):
            return [inputs["query"], inputs["positive"], inputs["negative"]], inputs["label"]

    observed = []
    trainer = build_paired_trainer_class(
        PairTrainer, lambda logits, count: observed.append((logits.values, count)) or "loss"
    )()
    wrapped = WrappedModel()
    inputs = {"query": ["q"], "positive": ["evidence"], "negative": ["other"], "label": Values([1])}
    assert trainer.compute_loss(wrapped, inputs, return_outputs=True) == ("loss", {})
    assert wrapped.calls == 1
    assert trainer.pairs == [("q", "evidence"), ("q", "other")]
    assert observed == [([0.7, -0.3], 1)]
    with pytest.raises(ValueError, match="长度不一致"):
        trainer.compute_loss(wrapped, {**inputs, "negative": []})
