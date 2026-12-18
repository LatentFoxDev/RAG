"""使用隔离的合成样本检查换页、分层配额和一次性执行顺序。"""

import json
from pathlib import Path

import evidence_rank as rank
import followup as flow
import pytest


def test_rank_budget_per_block_type():
    kinds = ["linear"] * 18 + ["full"] * 6
    ranks = rank.allocate(kinds, list(range(24)))
    for kind in set(kinds):
        picked = [r for r, t in zip(ranks, kinds, strict=True) if t == kind]
        assert sum(picked) == len(picked) * 16
        assert set(picked) == {8, 16, 24}
    for bad in ([0] * 24, [float("nan")] * 24):
        with pytest.raises(ValueError):
            rank.allocate(kinds, bad)


def example(tag):
    return {
        "payload": {
            "question": "示例",
            "sources": [{"source_id": "P1", "text": tag}, {"source_id": "P2", "text": "其他"}],
        },
        "images": {"P1": tag, "P2": "其他"},
        "target": {"claims": [{"references": [{"source_id": "P1"}]}]},
    }


def test_same_donor_and_preserve_evidence():
    base, changed = example("证据"), example("替代页")
    key, control, other = rank.matched_swap(base, changed)
    assert (key, control) == ("P1", "P2")
    assert other["images"] == {"P1": "证据", "P2": "替代页"}
    assert other["payload"]["sources"][1] == {"source_id": "P2", "text": "替代页"}
    assert base == example("证据") and changed == example("替代页")
    changed["images"]["P2"] = "额外换页"
    assert rank.matched_swap(base, changed) is None


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BASE", str(tmp_path / "mock-base"))
    monkeypatch.setenv("HOLD", str(tmp_path / "mock-holdout.jsonl"))
    flow.RUN.mkdir(parents=True)
    (flow.ROOT / "start_c.pid").write_text("1234")
    (flow.ROOT / "start_c.exit").write_text("0")
    (flow.ROOT / "stage").write_text("complete")
    return tmp_path


def test_c_failure_stops_sequence(sandbox):
    (flow.ROOT / "start_c.exit").write_text("1")
    with pytest.raises(RuntimeError, match="未成功结束"):
        flow.wait_c()


@pytest.mark.parametrize("incomplete", [True, False])
def test_sequence(sandbox, monkeypatch, incomplete):
    calls = []
    ref = {"adapter": None, "data_sha256": flow.HOLD_SHA, "rows": 60}
    truth = [
        {
            "id": i,
            "target": {"status": "answerable" if i < 50 else "insufficient"},
            "gold_source_groups": [["P1"]],
        }
        for i in range(60)
    ]
    monkeypatch.setattr(flow, "check_training", lambda g: Path(g) / "epoch-1")
    monkeypatch.setattr(flow, "baseline", lambda: (ref, truth, {}))

    def mock_run(stage, *args):
        calls.append(stage)
        if stage.startswith("eval_"):
            out = Path(args[args.index("--out") + 1])
            out.mkdir()
            adapter = Path(args[args.index("--adapter") + 1])
            flow.write(out / "run-config.json", {**ref, "adapter": str(adapter.resolve())})
            flow.write(
                out / "metrics.json",
                {
                    "data_sha256": flow.HOLD_SHA,
                    "counts": {
                        "all": {"n": 60},
                        "answer:answerable": {"n": 50},
                        "answer:insufficient": {"n": 10},
                    },
                },
            )
            with (out / "predictions.jsonl").open("x") as f:
                for r in truth[: 59 if incomplete else 60]:
                    print(json.dumps(dict(id=r["id"], gold=r["target"], citations=["P1"])), file=f)
        elif stage == "calibrate_E":
            flow.write(
                flow.RUN / "ranks.json", dict(data=flow.DATA_SHA, cases=[{}] * 32, ranks=[8, 16, 24] * 8)
            )

    monkeypatch.setattr(flow, "run", mock_run)
    if incomplete:
        with pytest.raises(RuntimeError, match="评估不完整"):
            flow.execute()
        assert calls == ["eval_C"]
    else:
        flow.execute()
        assert calls == ["eval_C", "calibrate_E", "train_E", "eval_E"]
        assert flow.read(flow.RUN / "status.json")["stage"] == "complete"
        assert flow.read(flow.RUN / "comparison.json")["E"]["full_citation_coverage"] == 50


def test_measure_residuals():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Layer(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])
            self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers))

        def forward(self, input_ids, features, **kwargs):
            for layer in self.layers:
                features = layer(features)
            return features

    def inputs(row, root):
        x = torch.tensor([[[0.0, 1.0] if row["id"] == "altered" else [1.0, 0.0]] * 8])
        return dict(input_ids=torch.ones((1, 8)), features=x), []

    toy = Toy()
    report = rank.measure(
        toy,
        SimpleNamespace(inputs=inputs),
        [({"id": "orig"}, {"id": "altered"}, {"id": "control"}, "P1", "P2")],
        "cpu",
    )
    assert min(report[0]["scores"]) > 0.99
    assert not any(layer._forward_hooks for layer in toy.layers)
