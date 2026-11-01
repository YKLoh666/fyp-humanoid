"""Tests for hand_pipeline.

Synthetic + hierarchy tests need no GPU, model or video.
Real-data tests run only after you attach your results:

    import test_hand_pipeline as T
    T.TestRealData.seq, T.TestRealData.kp_local = seq, kp_local
    T.run()
"""
import json
import os
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .hand_pipeline import (
    HANDS, WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP,
    HandBackend, HandDetection, HandSequence, PalmFrameNormalizer, WiLoRDetection,
    WiLoRNormalizer, bone_lengths, load_interface, palm_axes,
)

TOL_EXACT = 1e-6
TOL_BASE_STD_MM = 5.0
TOL_ROUTE_GAP_MM = 5.0
MIN_FINGER_COS = 0.95


def make_synthetic_hand():
    """Wrist-centred hand in arbitrary native axes: fingers along +x, palm toward -y."""
    P = np.random.default_rng(0).normal(scale=0.01, size=(21, 3))
    P[WRIST] = 0
    P[INDEX_MCP] = [0.09, 0, +0.015]
    P[MIDDLE_MCP] = [0.095, 0, +0.005]
    P[RING_MCP] = [0.09, 0, -0.005]
    P[PINKY_MCP] = [0.08, 0, -0.020]
    return P


def fake_detection(P_native, global_orient, wrist_offset, side="right", conf=0.9):
    """What WiLoR would return: native hand rotated by global_orient, wrist not at origin."""
    J = Rot.from_rotvec(global_orient).apply(P_native) + wrist_offset
    return WiLoRDetection(side=side, kp=J.astype(np.float32), det_conf=conf,
                          bbox=np.zeros(4, np.float32), betas=np.zeros(10, np.float32),
                          global_orient=np.asarray(global_orient, np.float32),
                          hand_pose=np.zeros((15, 3), np.float32), cam_t=np.zeros(3, np.float32),
                          focal=1.0)


def make_seq(n=30, seed=1, side="right"):
    rng = np.random.default_rng(seed)
    P = make_synthetic_hand()
    frames = [{side: fake_detection(P, rng.normal(size=3), rng.normal(scale=0.1, size=3), side)}
              for _ in range(n)]
    return HandSequence("fake", 30.0, (640, 480), frames)


class TestPalmAxes(unittest.TestCase):
    def test_orthonormal_right_handed(self):
        R = palm_axes(make_synthetic_hand())
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=TOL_EXACT)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6)

    def test_axes_point_where_defined(self):
        P = make_synthetic_hand()
        K = P @ palm_axes(P)
        self.assertGreater(K[MIDDLE_MCP, 1], 0)
        np.testing.assert_allclose(K[MIDDLE_MCP, [0, 2]], 0, atol=TOL_EXACT)
        self.assertGreater(K[INDEX_MCP, 0] - K[PINKY_MCP, 0], 0)


class TestNormalizers(unittest.TestCase):
    def setUp(self):
        self.seq = make_seq()
        self.wilor = WiLoRNormalizer().fit(self.seq)
        self.out_a = self.wilor.transform_sequence(self.seq)["right"]
        self.out_b = PalmFrameNormalizer().transform_sequence(self.seq)["right"]

    def test_R0_is_proper_rotation(self):
        R = self.wilor.R0["right"]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=TOL_EXACT)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6)

    def test_wrist_at_origin(self):
        for out in (self.out_a, self.out_b):
            np.testing.assert_allclose(out[:, WRIST], 0, atol=TOL_EXACT)

    def test_invariant_to_global_orient_and_translation(self):
        for out in (self.out_a, self.out_b):
            np.testing.assert_allclose(out, np.broadcast_to(out[0], out.shape), atol=1e-5)

    def test_both_routes_agree(self):
        np.testing.assert_allclose(self.out_a, self.out_b, atol=1e-5)

    def test_lands_in_interface_frame(self):
        K = self.out_a[0]
        np.testing.assert_allclose(K[MIDDLE_MCP, [0, 2]], 0, atol=1e-5)
        self.assertGreater(K[MIDDLE_MCP, 1], 0)
        self.assertGreater(K[INDEX_MCP, 0], K[PINKY_MCP, 0])

    def test_pure_rotation_keeps_bone_lengths(self):
        for out in (self.out_a, self.out_b):
            np.testing.assert_allclose(bone_lengths(out), bone_lengths(self.seq.kp_raw("right")), atol=1e-5)

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            WiLoRNormalizer().transform(self.seq.frames[0]["right"])


class TestSequence(unittest.TestCase):
    def test_missing_frames_are_nan_and_aligned(self):
        base = make_seq(10)
        seq = HandSequence("fake", 30.0, (640, 480), base.frames[:5] + [{}] + base.frames[5:])
        out = WiLoRNormalizer().fit(seq).transform_sequence(seq)
        self.assertEqual(out["right"].shape, (11, 21, 3))
        self.assertTrue(np.isnan(out["right"][5]).all())
        self.assertFalse(np.isnan(out["right"][4]).any())
        self.assertNotIn("left", out)                      # never-detected side is simply absent
        self.assertEqual(list(seq.valid("right")).count(False), 1)
        self.assertTrue(np.isnan(seq.det_conf("right")[5]))


class TestBackendHierarchy(unittest.TestCase):
    def test_predict_keeps_highest_confidence_per_side(self):
        P = make_synthetic_hand()
        lo = fake_detection(P, np.zeros(3), np.zeros(3), "right", conf=0.2)
        hi = fake_detection(P, np.zeros(3), np.zeros(3), "right", conf=0.8)
        lf = fake_detection(P, np.zeros(3), np.zeros(3), "left", conf=0.5)

        class Fake(HandBackend):
            name = "fake"
            def detect(self, frame): return [hi, lo, lf]     # high-confidence one comes first
            def default_normalizer(self): return PalmFrameNormalizer()

        res = Fake().predict(None)
        self.assertEqual(set(res), {"left", "right"})
        self.assertEqual(res["right"].det_conf, 0.8)
        Fake.detect = lambda self, f: [lo, hi]               # and order must not matter
        self.assertEqual(Fake().predict(None)["right"].det_conf, 0.8)

    def test_cannot_instantiate_abstract_backend(self):
        with self.assertRaises(TypeError):
            HandBackend()



def assert_sequences_equal(tc, a, b):
    tc.assertEqual((a.backend, a.fps, tuple(a.size), len(a)), (b.backend, b.fps, tuple(b.size), len(b)))
    tc.assertEqual(a.meta, b.meta)
    for i, (fa, fb) in enumerate(zip(a.frames, b.frames)):
        tc.assertEqual(set(fa), set(fb), f"frame {i}: sides differ")
        for side in fa:
            da, db = fa[side], fb[side]
            tc.assertIs(type(da), type(db))
            np.testing.assert_array_equal(da.kp, db.kp)
            np.testing.assert_array_equal(da.bbox, db.bbox)
            tc.assertAlmostEqual(da.det_conf, db.det_conf, places=6)
            if isinstance(da, WiLoRDetection):
                for name in ("betas", "global_orient", "hand_pose", "cam_t"):
                    np.testing.assert_array_equal(getattr(da, name), getattr(db, name))
                tc.assertEqual(da.focal, db.focal)


class TestSaveLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "seq")
        base = make_seq(12)
        # a gap in the middle, and a left hand that appears in only some frames
        left = fake_detection(make_synthetic_hand(), np.array([0.1, 0.2, 0.3]), np.zeros(3), "left")
        frames = base.frames[:5] + [{}] + base.frames[5:]
        frames[2] = {**frames[2], "left": left}
        frames[8] = {**frames[8], "left": left}
        self.seq = HandSequence("wilor", 30.0, (640, 480), frames, {"video": "x.mp4", "hand_conf": 0.1})
        self.norm = WiLoRNormalizer().fit(self.seq)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_is_lossless(self):
        self.seq.save(self.dir, self.norm)
        assert_sequences_equal(self, self.seq, HandSequence.load(self.dir))

    def test_roundtrip_without_normalizer(self):
        self.seq.save(self.dir)
        assert_sequences_equal(self, self.seq, HandSequence.load(self.dir))

    def test_loaded_sequence_renormalises_identically(self):
        self.seq.save(self.dir, self.norm)
        loaded = HandSequence.load(self.dir)
        again = WiLoRNormalizer().fit(loaded).transform_sequence(loaded)
        want = self.norm.transform_sequence(self.seq)
        for s in want:
            np.testing.assert_allclose(again[s], want[s], atol=1e-5, equal_nan=True)

    def test_plain_detections_roundtrip_as_plain(self):
        P = make_synthetic_hand()
        frames = [{"right": HandDetection("right", P.astype(np.float32), 0.7, np.ones(4, np.float32))}
                  for _ in range(4)]
        seq = HandSequence("mediapipe", 25.0, (320, 240), frames)
        seq.save(self.dir, PalmFrameNormalizer())
        loaded = HandSequence.load(self.dir)
        assert_sequences_equal(self, seq, loaded)
        self.assertNotIsInstance(loaded.frames[0]["right"], WiLoRDetection)

    def test_interface_matches_normalizer_and_masks(self):
        self.seq.save(self.dir, self.norm)
        data = load_interface(self.dir)
        want = self.norm.transform_sequence(self.seq)
        self.assertEqual(set(data.tracks), set(want))
        for s, tr in data.tracks.items():
            np.testing.assert_allclose(tr.kp_local, want[s], atol=1e-6, equal_nan=True)
            np.testing.assert_array_equal(tr.valid, self.seq.valid(s))
            self.assertTrue(np.isnan(tr.kp_local[~tr.valid]).all())
            self.assertFalse(np.isnan(tr.kp_local[tr.valid]).any())
        self.assertEqual(len(data.t), len(self.seq))
        self.assertAlmostEqual(data.t[1] - data.t[0], 1 / 30.0)

    def test_meta_documents_the_contract(self):
        self.seq.save(self.dir, self.norm)
        with open(os.path.join(self.dir, "meta.json")) as f:
            m = json.load(f)
        self.assertEqual(m["frame_definition"]["units"], "metres")
        self.assertEqual(m["normalizer"]["name"], "WiLoRNormalizer")
        self.assertIn("right", m["normalizer"]["state"]["R0"])
        self.assertEqual(m["params"]["hand_conf"], 0.1)
        self.assertEqual(m["n_frames"], 13)

    def test_interface_without_normalizer_raises(self):
        self.seq.save(self.dir)
        with self.assertRaises(ValueError):
            load_interface(self.dir)

    def test_unknown_format_version_rejected(self):
        self.seq.save(self.dir, self.norm)
        mp = os.path.join(self.dir, "meta.json")
        with open(mp) as f:
            m = json.load(f)
        m["format_version"] = 999
        with open(mp, "w") as f:
            json.dump(m, f)
        with self.assertRaises(ValueError):
            HandSequence.load(self.dir)
        with self.assertRaises(ValueError):
            load_interface(self.dir)


class TestRealData(unittest.TestCase):
    """Set TestRealData.seq and TestRealData.kp_local ({side: (T,21,3)}) before running."""
    seq = None
    kp_local = None

    def setUp(self):
        if self.seq is None or self.kp_local is None:
            self.skipTest("attach real data first")

    def test_something_was_detected(self):
        self.assertTrue(self.kp_local)

    def test_wrist_at_origin(self):
        for h, a in self.kp_local.items():
            np.testing.assert_allclose(a[self.seq.valid(h)][:, WRIST], 0, atol=TOL_EXACT)

    def test_bone_lengths_unchanged(self):
        for h, a in self.kp_local.items():
            v = self.seq.valid(h)
            with self.subTest(hand=h):
                np.testing.assert_allclose(bone_lengths(a[v]), bone_lengths(self.seq.kp_raw(h)[v]), atol=1e-5)

    def test_fingers_point_along_plus_y(self):
        for h, a in self.kp_local.items():
            v = a[self.seq.valid(h)][:, MIDDLE_MCP]
            cos = v[:, 1] / np.linalg.norm(v, axis=1)
            with self.subTest(hand=h):
                self.assertGreater(np.median(cos), MIN_FINGER_COS)

    def test_index_on_plus_x_of_pinky(self):
        for h, a in self.kp_local.items():
            with self.subTest(hand=h):
                self.assertGreater(np.nanmedian(a[:, INDEX_MCP, 0] - a[:, PINKY_MCP, 0]), 0)

    def test_finger_bases_stable(self):
        for h, a in self.kp_local.items():
            std_mm = np.nanstd(a[:, [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]], axis=0).max() * 1000
            print(f"[{h}] finger-base std: {std_mm:.2f} mm")
            with self.subTest(hand=h):
                self.assertLess(std_mm, TOL_BASE_STD_MM)

    def test_wilor_route_matches_keypoint_only_route(self):
        """The WiLoR-specific route and the backend-agnostic route should give the same kp_local."""
        alt = PalmFrameNormalizer().transform_sequence(self.seq)
        for h, a in self.kp_local.items():
            gap_mm = np.nanmean(np.linalg.norm(a - alt[h], axis=-1).max(axis=-1)) * 1000
            print(f"[{h}] mean max-joint gap, WiLoR route vs keypoint-only route: {gap_mm:.2f} mm")
            with self.subTest(hand=h):
                self.assertLess(gap_mm, TOL_ROUTE_GAP_MM)

    def test_left_right_thumb_on_same_x_side(self):
        if len(self.kp_local) < 2:
            self.skipTest("need both hands")
        sides = [np.sign(np.nanmedian(a[:, 4, 0] - a[:, PINKY_MCP, 0])) for a in self.kp_local.values()]
        self.assertEqual(len(set(sides)), 1)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            norm = WiLoRNormalizer().fit(self.seq)
            self.seq.save(d, norm)
            assert_sequences_equal(self, self.seq, HandSequence.load(d))
            data = load_interface(d)
            for h, a in self.kp_local.items():
                np.testing.assert_allclose(data.tracks[h].kp_local, a, atol=1e-6, equal_nan=True)
            print("saved size:", round(os.path.getsize(os.path.join(d, "sequence.npz")) / 1e6, 2), "MB")

    def test_detection_confidence_recorded(self):
        for h in self.kp_local:
            c = self.seq.det_conf(h)[self.seq.valid(h)]
            with self.subTest(hand=h):
                self.assertTrue(np.all((c >= 0) & (c <= 1)))


def run():
    unittest.main(module=__name__, argv=[""], exit=False, verbosity=2)


if __name__ == "__main__":
    run()