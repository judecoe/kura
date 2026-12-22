"""`kura tune` end to end, on generated pairs whose scores the test chooses."""

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kura import cli
from kura.datasets.qqp import QQPFormatError
from kura.embedding import ModelName, Vector
from kura.tune import scores as scores_module
from kura.tune.run import TuneConfig, load_pairs, summary, tune
from kura.tune.scores import EmbedFn

DIM = 64


class Vectors:
    """Hands out vectors so that each pair scores exactly what the test says."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)
        self.by_text: dict[str, Vector] = {}

    def pair(self, a: str, b: str, score: float) -> None:
        u, v = np.linalg.qr(self.rng.normal(size=(DIM, 2)))[0].T  # orthonormal
        self.by_text[a] = u.astype(np.float32)
        self.by_text[b] = (score * u + np.sqrt(1 - score**2) * v).astype(np.float32)

    def make_embed(self, _: ModelName) -> EmbedFn:
        return self.by_text.get


def dataset(tmp_path: Path, vectors: Vectors, n: int = 4000) -> Path:
    """Acceptable pairs score 0.85 to 1.0 and every other pair exactly 0.6, so both
    halves agree that 0.601 is the loosest safe threshold. (With overlapping
    scores, which halves are lucky decides the result; see docs/decisions.md.)
    One pair has an unreadable prompt."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        acceptable = bool(rng.random() < 0.4)
        score = rng.uniform(0.85, 1.0) if acceptable else 0.6
        a, b = f"prompt {i}a", f"prompt {i}b"
        vectors.pair(a, b, float(score))
        rows.append({"id": f"p{i}", "a": a, "b": b, "acceptable": acceptable})
    rows.append({"id": "unreadable", "a": "x", "b": "not embeddable", "acceptable": True})
    vectors.by_text["x"] = vectors.by_text["prompt 0a"]
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def near_miss_file(tmp_path: Path, vectors: Vectors, *scores: float) -> Path:
    rows = []
    for i, score in enumerate(scores):
        a, b = f"near miss {i}a", f"near miss {i}b"
        vectors.pair(a, b, score)
        rows.append({"id": f"neg-{i}", "category": "negation", "a": a, "b": b})
    path = tmp_path / "near_miss.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def config(tmp_path: Path, pairs: Path, near_miss: Path | None, **kw: Any) -> TuneConfig:
    return TuneConfig(
        pairs_path=pairs,
        qqp=False,
        near_miss_path=near_miss,
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
        **kw,
    )


def test_verified_run_writes_config_and_results(tmp_path: Path) -> None:
    vectors = Vectors()
    pairs = dataset(tmp_path, vectors)
    rec, out = tune(config(tmp_path, pairs, None), vectors.make_embed)

    assert rec.verified
    assert rec.chosen is not None and rec.held_out is not None
    assert rec.chosen.threshold == rec.held_out.threshold == 0.601
    assert rec.held_out.interval is not None and rec.held_out.interval[1] <= 0.05
    env = (out / "kura.env").read_text()
    assert f"KURA_SEMANTIC_THRESHOLD={rec.chosen.threshold:.3f}\n" in env
    assert "KURA_EMBED_MODEL=all-MiniLM-L6-v2\n" in env

    meta = json.loads((out / "meta.json").read_text())
    split = meta["split"]
    assert split["tuning_pairs"] + split["held_out_pairs"] == meta["input"]["pairs"] == 4001
    assert meta["unreadable_pairs"] == 1
    assert meta["near_miss"] is None

    result = json.loads((out / "result.json").read_text())
    assert result["chosen_held_out"]["threshold"] == rec.chosen.threshold
    sweep = json.loads((out / "sweep.json").read_text())
    assert len(sweep["tuning"]) == len(sweep["held_out"]) == 501

    with gzip.open(out / "scores.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 4001
    assert set(rows[0]) == {"id", "set", "acceptable", "score"}  # no prompt text
    assert next(r for r in rows if r["id"] == "unreadable")["score"] is None
    assert "VERIFIED" in summary(rec)


def test_near_miss_pairs_raise_the_threshold(tmp_path: Path) -> None:
    vectors = Vectors()
    pairs = dataset(tmp_path, vectors)
    near = near_miss_file(tmp_path, vectors, 0.7, 0.97)
    rec, out = tune(config(tmp_path, pairs, near), vectors.make_embed)
    assert rec.labels_only is not None and rec.labels_only.threshold < 0.97
    assert rec.floor == 0.971
    assert rec.chosen is not None and rec.chosen.threshold >= 0.971
    result = json.loads((out / "result.json").read_text())
    assert [p["score"] for p in result["near_miss_pairs"]] == pytest.approx([0.7, 0.97], abs=1e-5)


def test_same_seed_same_answer_and_the_cache_is_reused(tmp_path: Path) -> None:
    vectors = Vectors()
    pairs = dataset(tmp_path, vectors)
    first, out1 = tune(config(tmp_path, pairs, None), vectors.make_embed)
    again, out2 = tune(config(tmp_path, pairs, None), lambda _: pytest.fail("embedded again"))
    assert first == again
    assert json.loads((out2 / "meta.json").read_text())["scores_from_cache"] is True
    assert out1 != out2  # both runs kept, even within the same second
    other, _ = tune(config(tmp_path, pairs, None, seed=7), vectors.make_embed)
    assert other.chosen is not None and first.chosen is not None
    assert other.chosen.hits != first.chosen.hits  # a different split, so different counts


def test_unverified_run_writes_no_config_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vectors = Vectors()
    pairs = dataset(tmp_path, vectors)
    near = near_miss_file(tmp_path, vectors, 1.0)  # no threshold can clear this one
    monkeypatch.setattr(scores_module, "load_model", vectors.make_embed)
    paths = ["--cache-dir", str(tmp_path / "cache"), "--out-dir", str(tmp_path / "out")]
    code = cli.main(["tune", "--pairs", str(pairs), "--near-miss", str(near), *paths])
    assert code == 1
    assert "NOT VERIFIED" in capsys.readouterr().out
    [out] = (tmp_path / "out").iterdir()
    assert not (out / "kura.env").exists()
    assert json.loads((out / "result.json").read_text())["verified"] is False


def test_cli_needs_an_input_and_an_existing_near_miss_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["tune"])
    with pytest.raises(SystemExit):
        cli.main(["tune", "--pairs", "p.jsonl", "--near-miss", str(tmp_path / "missing.jsonl")])


def test_qqp_input_is_checksum_verified(tmp_path: Path) -> None:
    fake = tmp_path / "QQP-clean.zip"
    fake.write_bytes(b"not the real file")
    with pytest.raises(QQPFormatError, match="sha256"):
        load_pairs(TuneConfig(pairs_path=fake, qqp=True, near_miss_path=None))


def test_rejects_an_impossible_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target"):
        tune(config(tmp_path, tmp_path / "unused.jsonl", None, target=0.0))
