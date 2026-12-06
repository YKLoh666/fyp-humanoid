"""Dataset expansion must support a read-only preview without inference."""

from types import SimpleNamespace

from hand_motion._core.data import build_cli
from hand_motion._core.cli import main


def test_preview_never_builds_or_deletes(monkeypatch, tmp_path, capsys):
    cache = tmp_path / "cached.pkl"
    cache.write_bytes(b"preserve")
    sequence = SimpleNamespace(subject="s01")
    monkeypatch.setattr(build_cli, "discover_sequences", lambda cfg: ([sequence], []))
    monkeypatch.setattr(build_cli, "det_cache_path", lambda cfg, seq: cache)
    monkeypatch.setattr(build_cli, "is_done", lambda cfg, seq: False)
    monkeypatch.setattr(build_cli, "select_sequences", lambda cfg, seqs: seqs)

    def forbidden(*args, **kwargs):
        raise AssertionError("preview must not build, freeze splits or delete files")

    monkeypatch.setattr(build_cli, "run_all", forbidden)
    monkeypatch.setattr(build_cli, "_run_sharded", forbidden)
    monkeypatch.setattr(build_cli, "_try_unlink", forbidden)
    monkeypatch.setattr(build_cli, "freeze_splits", forbidden)
    main(["build", "--dry-run", "--cap", "0", "--cache-only", "--force"])
    assert "selected: 1" in capsys.readouterr().out
    assert cache.read_bytes() == b"preserve"


def test_force_rebuild_leaves_existing_pairs_for_atomic_replacement(monkeypatch, tmp_path):
    existing = tmp_path / "seqs" / "s01" / "existing.npz"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"previous pair")

    def build(cfg):
        assert cfg.force_rebuild
        assert existing.read_bytes() == b"previous pair"
        return [], []

    monkeypatch.setattr(build_cli, "run_all", build)
    main(["build", "--work-dir", str(tmp_path), "--shards", "1", "--force", "--no-index"])
    assert existing.read_bytes() == b"previous pair"


def test_pair_with_old_split_is_rebuilt(tmp_path):
    import json

    import numpy as np

    from hand_motion._core.data.build import SCHEMA_VERSION, is_done, out_path
    from hand_motion._core.config import Config

    config = Config(work_dir=tmp_path)
    sequence = SimpleNamespace(subject="s07", name="recording", split="train")
    path = out_path(config, sequence)
    path.parent.mkdir(parents=True)
    metadata = {
        "pipeline_hash": config.pipeline_hash(),
        "schema_version": SCHEMA_VERSION,
        "split": "val",
    }
    np.savez(path, meta=json.dumps(metadata), frame_indices=[0], annotation_indices=[0])
    assert not is_done(config, sequence)

    metadata["split"] = "train"
    np.savez(path, meta=json.dumps(metadata), frame_indices=[0], annotation_indices=[0])
    assert is_done(config, sequence)
