"""End-to-end smoke test of scripts 02-05 on fake data (no ARCTIC, WiLoR or GPU needed)."""
import subprocess
import sys
from pathlib import Path

import pytest

from fake_work import write_fake_work

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(script, *args, check=True):
    r = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(f"{script} failed:\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    return r


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return write_fake_work(tmp_path_factory.mktemp("work"))


def test_pipeline_scripts_end_to_end(work):
    run("02_tune_baselines.py", "--work-dir", work, "--search", "grid")
    assert (work / "baselines.json").exists() and (work / "results" / "baseline_grid.csv").exists()

    run("02_tune_baselines.py", "--work-dir", work, "--search", "optuna")
    assert (work / "baselines.json").exists() and (work / "results" / "baseline_trials.csv").exists()

    run("03_train.py", "--model", "fc", "--steps", 120, "--window", 32, "--work-dir", work, "--device", "cpu")
    run("03_train.py", "--model", "transformer", "--steps", 120, "--window", 32, "--work-dir", work, "--device", "cpu")
    ckpts = sorted((work / "models").glob("*.pt"))
    assert len(ckpts) == 2 and all("valS09".lower() in c.name.lower() or "val" in c.name for c in ckpts)

    r = run("04_evaluate.py", "--split", "val", "--models", *ckpts, "--work-dir", work, "--device", "cpu")
    for name in ("raw", "hampel_linear", "hampel_linear_savgol", "kalman_rts", ckpts[0].stem, ckpts[1].stem):
        assert name in r.stdout, name
    assert (work / "results" / "summary_val.csv").exists() and (work / "results" / "table_val.txt").exists()
    assert not (work / "results" / "TEST_LOCK.json").exists()


def test_test_split_is_protected(work):
    ckpt = sorted((work / "models").glob("fc*.pt"))
    r = run("04_evaluate.py", "--split", "test", "--models", *ckpt, "--work-dir", work, check=False)
    assert r.returncode != 0 and "--final" in (r.stdout + r.stderr)             # refuses without --final
    run("04_evaluate.py", "--split", "test", "--final", "--models", *ckpt, "--work-dir", work, "--device", "cpu")
    assert (work / "results" / "TEST_LOCK.json").exists()
    r = run("04_evaluate.py", "--split", "test", "--final", "--models", *ckpt, "--work-dir", work, check=False)
    assert r.returncode != 0 and "already evaluated" in (r.stdout + r.stderr)   # and refuses to run twice


def test_training_never_sees_test_subjects(work):
    from fyp_humanoid.data import load_samples
    dev = load_samples(work / "seqs", ("train", "val"), verbose=False)
    assert {s.subject for s in dev} == {"s01", "s02", "s09"} and all(s.split != "test" for s in dev)
