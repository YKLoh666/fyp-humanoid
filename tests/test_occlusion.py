from dataclasses import replace

import numpy as np
import pytest

from fyp_humanoid.config import RefinementConfig
from fyp_humanoid.data import HaloDataset, Recording, prepare
from fyp_humanoid.visibility import mine_visibility_masks, occlusion_groups, raycast_details


def test_external_rays_depth_ambiguity_and_invalid_geometry():
    vertices = np.array([[[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]]])
    joints = np.array([[[0, 0, 1], [0, 0, 0.3], [0, 0, 0.5005], [np.nan, 0, 1]]])
    occ, known, ambiguous = raycast_details(joints, vertices, [[0, 1, 2]])
    np.testing.assert_array_equal(occ, [[True, False, False, False]])
    np.testing.assert_array_equal(known, [[True, True, False, False]])
    np.testing.assert_array_equal(ambiguous, [[False, False, True, False]])
    _, known, _ = raycast_details(joints, vertices * np.nan, [[0, 1, 2]])
    assert not known.any()


def test_source_unknowns_and_out_of_frame_stay_separate():
    joints = np.array([[[0, 0, 1], [100, 0, 1], [np.nan, 0, 1]]])
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    visible, src = mine_visibility_masks(joints, K, 100, 100)
    assert not visible.any()
    assert not src["known"][0, 0]  # no mesh is not verified visibility
    assert src["oof"][0, 1] and src["known"][0, 1]
    assert not src["known"][0, 2]
    mesh = {
        "verts": np.array([[[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]]]),
        "faces": np.array([[0, 1, 2]]),
    }
    _, src = mine_visibility_masks(joints, K, 100, 100, obj_seq=mesh)
    assert src["occ_obj"][0, 0] and src["obj_known"][0, 0]
    assert src["known"][0, 0]  # positive known source is enough to establish occlusion
    assert not src["hand_known"].any()
    assert not src["occ_obj"][0, 1]


def annotated_recording():
    n = 80
    raw = np.ones((n, 2, 21, 3), np.float32) * 0.03
    raw[..., 2] += 0.6
    shape = (n, 2, 21)
    obj = np.zeros(shape, bool)
    obj[55:, :, 1:12] = True
    r = Recording(
        "s01",
        "unit",
        "train",
        raw.copy(),
        raw.copy(),
        np.ones((n, 2)),
        np.arange(n),
        np.arange(n) / 30,
        None,
        np.eye(3),
        np.array([""] * n),
        {},
        object_occlusion=obj,
        object_occlusion_known=np.ones(shape, bool),
        hand_occlusion=np.zeros(shape, bool),
        hand_occlusion_known=np.ones(shape, bool),
        out_of_frame=np.zeros(shape, bool),
    )
    return r


def test_geometry_labels_never_change_model_features():
    r = annotated_recording()
    first = prepare(r, 0, RefinementConfig())["features"]
    r.object_occlusion[:] = ~r.object_occlusion
    second = prepare(r, 0, RefinementConfig())["features"]
    np.testing.assert_array_equal(first, second)


def test_groups_cross_occlusion_with_detector_availability():
    r = annotated_recording()
    r.raw[60:63, 0] = np.nan
    r.raw[10:13, 0] = np.nan
    groups = occlusion_groups(r, 0)
    assert groups["occluded_missing"][61].all()
    assert groups["clear_missing"][11].all()
    assert not groups["clear_missing"][61].any()
    assert groups["occlusion_severe"][61].all()
    r.object_occlusion_known[10, 0] = False
    assert not occlusion_groups(r, 0)["clear_missing"][10].any()


def test_balanced_window_weights_are_finite_capped_and_optional():
    config = RefinementConfig(occlusion_balanced=True, min_detections=1)
    r = annotated_recording()
    dataset = HaloDataset([r], config)
    weights = dataset.sampling_weights().numpy()
    assert len(weights) == len(dataset)
    assert np.isfinite(weights).all() and (weights > 0).all() and weights.max() <= 3
    assert len(dataset.sampling_counts) >= 2
    r.object_occlusion_known = None
    with pytest.raises(ValueError, match="annotat"):
        dataset.sampling_weights()
    # Ordinary training still works without geometry labels.
    x, _target, _valid = HaloDataset([r], replace(config, occlusion_balanced=False))[0]
    assert x.shape == (61, 85)


def test_articulation_uses_official_part_labels(tmp_path):
    import json

    from fyp_humanoid.arctic.objects import _top_vertex_mask

    (tmp_path / "parts.json").write_text(json.dumps([0, 1, 0, 1]))
    np.testing.assert_array_equal(_top_vertex_mask(tmp_path, 4), [True, False, True, False])
    with pytest.raises(ValueError, match="invalid"):
        _top_vertex_mask(tmp_path, 5)
