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


def test_train_script_variants_train_and_evaluate(work):
    """The new training options through the real scripts: mask-token input, masked-GT pretraining, acceleration weight."""
    import pandas as pd
    run("03_train.py", "--model", "fc", "--steps", 40, "--window", 32, "--gap-mode", "mask_token", "--pretrain-steps", 40,
        "--acc-weight", 0.5, "--fc-hidden", 64, "--work-dir", work, "--device", "cpu")
    (ckpt,) = (work / "models").glob("fc-h64-mask-pre40_acc0.5_*.pt")             # variant is part of the name: no overwriting
    hist = pd.read_csv(next((work / "results").glob("history_fc-h64-mask-pre40_acc0.5_*.csv")))
    assert {"pretrain", "finetune"} == set(hist.phase) and {"val_acc", "val_obj", "baseline_obj"} <= set(hist.columns)
    r = run("04_evaluate.py", "--split", "val", "--models", ckpt, "--work-dir", work, "--device", "cpu")
    assert ckpt.stem in r.stdout


def test_evaluate_dev_split_scores_baselines_on_train_plus_val(work):
    r = run("04_evaluate.py", "--split", "dev", "--work-dir", work, "--device", "cpu")
    assert "hampel_linear" in r.stdout and "optimistic" not in r.stdout
    assert "s01" in r.stdout and "s09" in r.stdout                                  # train AND val subjects
    assert (work / "results" / "table_dev.txt").exists()
    ckpt = sorted((work / "models").glob("fc*.pt"))[0]
    r = run("04_evaluate.py", "--split", "dev", "--models", ckpt, "--work-dir", work, "--device", "cpu")
    assert "optimistic" in r.stdout                                                 # learned models were fit on train: warned


def _inject_far_detections(work, subject, n_frames=4, z=3.4):
    """Overwrite a few wrist detections of one subject's first sequence with a far-away depth (a WiLoR hallucination)."""
    import numpy as np
    p = sorted((work / "seqs" / subject).glob("*.npz"))[0]
    with np.load(p) as zf:
        d = {k: zf[k] for k in zf.files}
    P = d["left_pred_cam"].copy()
    idx = np.flatnonzero(np.isfinite(P[:, 0, 0]))[10:10 + n_frames]
    P[idx, :, 2] += z
    d["left_pred_cam"] = P
    np.savez(p, **d)
    return p, idx


def test_depth_census_counts_far_detections_per_subject_without_using_labels(tmp_path):
    work = write_fake_work(tmp_path)
    r = run("06_diagnose_outliers.py", "--depth-census", "--work-dir", work)
    assert "no ground truth used" in r.stdout and "s09" in r.stdout
    import pandas as pd
    from fyp_humanoid.config import Config
    from importlib import util
    spec = util.spec_from_file_location("diag", SCRIPTS / "06_diagnose_outliers.py"); diag = util.module_from_spec(spec); spec.loader.exec_module(diag)
    before = diag.depth_census(Config(work_dir=work).seq_dir).set_index("subject")
    assert (before.z_gt1_5 == 0).all()
    _, idx = _inject_far_detections(work, "s09", n_frames=4)
    after = diag.depth_census(Config(work_dir=work).seq_dir).set_index("subject")
    assert after.loc["s09", "z_gt1_5"] == 4 and after.loc["s09", "hand_seqs_with_gt1_5"] == 1 and after.loc["s09", "z_max"] > 3
    assert (after.drop("s09").z_gt1_5 == 0).all()                                   # the other subjects are untouched


def test_evaluate_with_depth_gate_is_labelled_and_does_not_overwrite_ungated_results(tmp_path):
    work = write_fake_work(tmp_path)
    run("02_tune_baselines.py", "--work-dir", work, "--search", "grid")
    run("04_evaluate.py", "--split", "val", "--work-dir", work, "--device", "cpu")
    _inject_far_detections(work, "s09", n_frames=4)
    r = run("04_evaluate.py", "--split", "val", "--max-depth", "1.5", "--work-dir", work, "--device", "cpu")
    assert "depth gate 1.5 m applied to ALL methods" in r.stdout
    res = work / "results"
    assert (res / "table_val.txt").exists() and (res / "table_val_gate1.5.txt").exists()
    assert (res / "summary_val.csv").exists() and (res / "summary_val_gate1.5.csv").exists()
    ungated = (res / "table_val.txt").read_text(); gated = (res / "table_val_gate1.5.txt").read_text()
    assert ungated != gated                                                          # the gate changed the numbers on the injected spikes


def test_train_with_depth_gate_records_it_and_evaluate_warns_on_mismatch(work):
    run("03_train.py", "--model", "fc", "--steps", 20, "--window", 32, "--batch", 16, "--max-depth", 1.5, "--work-dir", work, "--device", "cpu")
    (ckpt,) = (work / "models").glob("fc-gate1.5_acc1_*.pt")                         # the gate is part of the name
    from fyp_humanoid.train import load_checkpoint
    assert load_checkpoint(ckpt)[1].max_depth == 1.5
    r = run("04_evaluate.py", "--split", "val", "--models", ckpt, "--work-dir", work, "--device", "cpu")          # evaluated WITHOUT the gate
    assert "WARNING" in r.stdout and "depth gate 1.5 m but is evaluated with inf m" in r.stdout
    r = run("04_evaluate.py", "--split", "val", "--models", ckpt, "--max-depth", 1.5, "--work-dir", work, "--device", "cpu")
    assert "WARNING" not in r.stdout