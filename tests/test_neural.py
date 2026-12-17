import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from hand_motion._core.config import Config, MotionConfig, NeuralConfig
from hand_motion._core.refinement.motion import decode
from hand_motion._core.refinement.neural import (
    JointDecoder,
    ResidualModel,
    exponential,
    infer_prepared,
    prepare,
)


def test_exponential_has_finite_zero_gradients_and_proper_rotations():
    vector = torch.zeros(2, 16, 3, requires_grad=True)
    rotations = exponential(vector)
    rotations[..., 0, 1].sum().backward()
    assert torch.isfinite(vector.grad).all()
    vector = torch.randn(4, 3) * 0.1
    rotation = exponential(vector)
    torch.testing.assert_close(rotation @ rotation.transpose(-1, -2), torch.eye(3).expand(4, 3, 3))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(4))


def test_compact_decoder_matches_mano_and_backpropagates():
    if not (Config().mano_dir / "mano/MANO_RIGHT.pkl").exists():
        pytest.skip("licensed MANO required")
    decoder = JointDecoder()
    rng = np.random.default_rng(4)
    beta = rng.normal(0, 0.2, 10)
    r = Rotation.from_rotvec(rng.normal(0, 0.1, (8 * 16, 3))).as_matrix().reshape(8, 16, 3, 3)
    rest, tips = decoder.rest(beta)
    matrix = torch.tensor(r[None], dtype=torch.float32, requires_grad=True)
    result = decoder(matrix, torch.tensor(rest[None]), torch.tensor(tips[None]))
    expected = decode(r, np.broadcast_to(beta, (8, 10)), np.broadcast_to(np.eye(3), (8, 3, 3)), 1)
    np.testing.assert_allclose(result.detach().numpy()[0], expected, atol=2e-7)
    result.square().mean().backward()
    assert torch.isfinite(matrix.grad).all() and matrix.grad.abs().sum() > 0


@pytest.mark.parametrize("objective", ["orientation", "wrist"])
def test_identity_chunking_and_geometry_preservation(objective):
    from hand_motion._core.data import load_recording

    files = sorted(Config().seq_dir.glob("s05/*.npz"))
    if not files or not (Config().mano_dir / "mano/MANO_RIGHT.pkl").exists():
        pytest.skip("paired recording and MANO required")
    recording = load_recording(files[0])
    decoder = JointDecoder()
    model = ResidualModel(NeuralConfig(hidden=8, objective=objective)).eval()
    for side in range(2):
        data, base = prepare(recording, side, MotionConfig(), decoder)
        out = infer_prepared(data, model, decoder)
        np.testing.assert_allclose(out["joints"], base["joints"], atol=3e-7, equal_nan=True)
        torch.nn.init.normal_(model.head.weight, std=0.01)
        full = infer_prepared(data, model, decoder, chunk_size=10000)
        chunks = infer_prepared(data, model, decoder, chunk_size=37)
        np.testing.assert_allclose(full["joints"], chunks["joints"], atol=3e-7, equal_nan=True)
        valid = full["valid"]

        def aperture(joints):
            return np.linalg.norm(joints[:, [8, 12, 16, 20]] - joints[:, 4:5], axis=-1)

        np.testing.assert_allclose(
            aperture(full["joints"])[valid], aperture(base["joints"])[valid], atol=3e-7
        )
        if objective == "wrist":
            from hand_motion._core.utils import runs

            for a, b in runs(valid):
                np.testing.assert_allclose(
                    full["joints"][a:b, 0].mean(0), base["joints"][a:b, 0].mean(0), atol=3e-7
                )
        torch.nn.init.zeros_(model.head.weight)


@pytest.mark.parametrize("objective", ["orientation", "wrist"])
def test_loss_masks_invalid_gt_and_backpropagates(objective):
    from hand_motion._core.refinement.neural import loss

    local = torch.randn(2, 31, 21, 3, requires_grad=True)
    wrist = torch.randn(2, 31, 3, requires_grad=True)
    gt = torch.randn(2, 31, 21, 3)
    gt[0, 4] = float("nan")
    value = loss(
        local, wrist, gt, torch.ones(2, 31, dtype=torch.bool), torch.zeros(2, 31, 3), objective
    )
    value.backward()
    gradient = local.grad if objective == "orientation" else wrist.grad
    assert torch.isfinite(value) and torch.isfinite(gradient).all()
    assert gradient[0, 4].abs().sum() == 0


def test_correction_type_survives_checkpoint_loading(tmp_path):
    from dataclasses import asdict

    from hand_motion._core.refinement.neural import checkpoint

    if not (Config().mano_dir / "mano/MANO_RIGHT.pkl").exists():
        pytest.skip("MANO required")
    for objective in ("orientation", "wrist"):
        config = NeuralConfig(hidden=8, objective=objective)
        model = ResidualModel(config)
        path = tmp_path / f"{objective}.pt"
        torch.save(
            {"schema_version": 2, "model": model.state_dict(), "neural_config": asdict(config)},
            path,
        )
        loaded, _, _ = checkpoint(str(path), path.stat().st_mtime_ns)
        assert loaded.config.objective == objective and loaded.head.out_features == 3
