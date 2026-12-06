"""Optional external-occlusion diagnostics for paired recordings."""

import numpy as np

from hand_motion._core.constants import mano_hand_faces
from hand_motion._core.geometry import project_joints_cam


def out_of_frame_mask(J_cam, K, W, H):
    uv, z = project_joints_cam(J_cam, K)
    inside = (
        (z > 1e-6) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    )
    return ~inside


def raycast_details(joints_cam, verts_cam, faces, eps=1e-3):
    """External-mesh depth proxy. Near-target hits are ambiguous, never clear."""
    import trimesh

    shape = joints_cam.shape[:2]
    occluded, known, ambiguous = [np.zeros(shape, bool) for _ in range(3)]
    for t, joints in enumerate(joints_cam):
        vertices = verts_cam[t]
        if vertices is None or not np.isfinite(vertices).all():
            continue
        valid = np.isfinite(joints).all(-1) & (joints[:, 2] > 0)
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        distance = np.linalg.norm(joints[indices], axis=-1)
        directions = joints[indices] / distance[:, None]
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        locations, rays, _ = mesh.ray.intersects_location(
            np.zeros_like(directions), directions, multiple_hits=True
        )
        first = np.full(len(indices), np.inf)
        np.minimum.at(first, rays, np.linalg.norm(locations, axis=-1))
        near = np.abs(first - distance) <= eps
        occluded[t, indices] = first < distance - eps
        ambiguous[t, indices] = near
        known[t, indices] = ~near
    return occluded, known, ambiguous


def raycast_occlusion(joints_cam, verts_cam, faces, eps=1e-3):
    """Boolean external occlusion; use raycast_details when unknown labels matter."""
    return raycast_details(joints_cam, verts_cam, faces, eps)[0]


def mine_visibility_masks(
    joints_cam,
    K,
    W,
    H,
    *,
    obj_seq=None,
    contralateral_verts_cam=None,
    mine_mesh_occlusion=True,
    mano_dir=None,
):
    """Independent external-occluder labels; no same-hand/self-visibility claim."""
    finite = np.isfinite(joints_cam).all(-1)
    oof = out_of_frame_mask(joints_cam, K, W, H)
    src = {"oof": oof, "oof_known": finite}
    for name, vertices, faces in (
        (
            "obj",
            obj_seq["verts"] if obj_seq is not None else None,
            obj_seq["faces"] if obj_seq is not None else None,
        ),
        (
            "hand",
            contralateral_verts_cam,
            mano_hand_faces(mano_dir)
            if contralateral_verts_cam is not None and mine_mesh_occlusion
            else None,
        ),
    ):
        occ, known, ambiguous = [np.zeros(finite.shape, bool) for _ in range(3)]
        if mine_mesh_occlusion and vertices is not None:
            occ, known, ambiguous = raycast_details(joints_cam, vertices, faces)
        src[f"occ_{name}"] = occ & ~oof
        src[f"{name}_known"] = known & ~oof
        src[f"{name}_ambiguous"] = ambiguous & ~oof
    positive = src["occ_obj"] | src["occ_hand"]
    external_known = positive | (src["obj_known"] & src["hand_known"])
    src["known"] = finite & (oof | external_known)
    visible = finite & ~oof & external_known & ~positive
    return visible.astype(np.int8), src


def occlusion_groups(recording, side):
    """Joint-level evaluation groups from geometry, independent of detections."""
    shape = recording.gt[:, side].shape[:2]
    if recording.object_occlusion_known is None:
        return {}
    obj, other = recording.object_occlusion[:, side], recording.hand_occlusion[:, side]
    obj_known = recording.object_occlusion_known[:, side]
    hand_known = recording.hand_occlusion_known[:, side]
    oof = recording.out_of_frame[:, side]
    positive = (obj & obj_known) | (other & hand_known)
    known = positive | (obj_known & hand_known)
    clear = known & ~positive & ~oof
    frame_occ = positive[:, 1:].any(-1)
    frame_clear = clear[:, 1:].all(-1)
    groups = {
        "object_occluded": obj & obj_known,
        "other_hand_occluded": other & hand_known,
        "externally_clear": clear,
        "occlusion_unknown": ~known & ~oof,
        "out_of_frame": oof,
    }
    detected = np.isfinite(recording.raw[:, side]).all((1, 2))
    for name, frames in (("occluded", frame_occ), ("clear", frame_clear)):
        for suffix, availability in (("detected", detected), ("missing", ~detected)):
            groups[f"{name}_{suffix}"] = np.broadcast_to((frames & availability)[:, None], shape)
    full_known = known[:, 1:].all(-1) & ~oof[:, 1:].any(-1)
    severity = positive[:, 1:].mean(-1)
    for name, low, high in (("mild", 0, 0.25), ("moderate", 0.25, 0.5), ("severe", 0.5, 1.0)):
        frames = full_known & (severity > low) & (severity <= high)
        groups[f"occlusion_{name}"] = np.broadcast_to(frames[:, None], shape)
    return groups


def annotate_sequences(directory, cfg, destination):
    """Enrich existing paired files atomically, without WiLoR or GT replacement."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tqdm.auto import tqdm

    from hand_motion._core.data.arctic.gt import build_mano_layers
    from hand_motion._core.data.arctic.objects import load_object_sequence
    from hand_motion._core.data.build import _contralateral_verts
    from hand_motion._core.constants import SIDES
    from hand_motion._core.utils import atomic_savez

    layers, _ = build_mano_layers(cfg.mano_dir)
    report = []
    files = sorted(
        path for path in Path(directory).glob("s*/*.npz") if not path.name.endswith(".tmp.npz")
    )
    for path in tqdm(files, desc="Annotate external occlusion"):
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        meta = json.loads(str(data["meta"]))
        seq = SimpleNamespace(subject=meta["subject"], name=meta["seq"])
        indices = data["annotation_indices"]
        R, T = data["cam_R"], data["cam_T"]
        obj = load_object_sequence(seq, len(indices), R, T, cfg, indices=indices)
        gt_path = cfg.data_root / "raw_seqs" / seq.subject / f"{seq.name}.mano.npy"
        gt = np.load(gt_path, allow_pickle=True).item()
        for side in SIDES:
            gt[side] = dict(gt[side])
            for key in ("rot", "pose", "trans"):
                gt[side][key] = np.asarray(gt[side][key])[indices]
        contra = _contralateral_verts(layers, gt, R, T, len(indices), cfg)
        for side in SIDES:
            width, height = data["img_wh"]
            mask, source = mine_visibility_masks(
                data[f"{side}_gt_cam"],
                data["K"],
                width,
                height,
                obj_seq=obj,
                contralateral_verts_cam=contra[side],
                mano_dir=cfg.mano_dir,
            )
            data.update(visibility_arrays(side, mask, source))
            report.append(
                {
                    "recording": f"{seq.subject}/{seq.name}",
                    "side": side,
                    "object_known_joints": int(source["obj_known"].sum()),
                    "out_of_frame_joints": int((source["oof"] & source["oof_known"]).sum()),
                    "externally_clear_joints": int(mask.sum()),
                    "object_occluded_joints": int(source["occ_obj"].sum()),
                    "other_hand_known_joints": int(source["hand_known"].sum()),
                    "other_hand_occluded_joints": int(source["occ_hand"].sum()),
                    "ambiguous_joints": int(
                        (source["obj_ambiguous"] | source["hand_ambiguous"]).sum()
                    ),
                }
            )
        meta["occlusion_annotation"] = {
            "version": 1,
            "depth_tolerance_m": 0.001,
            "definition": "external-mesh camera-to-joint depth proxy; self-occlusion not measured",
            "object_mesh_available": obj is not None,
            "per_source_unknown": True,
        }
        data["meta"] = json.dumps(meta)
        atomic_savez(path, **data)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "annotation.json").write_text(json.dumps(report, indent=2))
    return report


def visibility_arrays(side, mask, src):
    return {
        f"{side}_vis_mask": mask,
        f"{side}_visibility_known": src["known"],
        f"{side}_vis_out_of_frame": src["oof"],
        f"{side}_vis_oof_known": src["oof_known"],
        f"{side}_vis_occluded_obj": src["occ_obj"],
        f"{side}_vis_obj_known": src["obj_known"],
        f"{side}_vis_occluded_hand": src["occ_hand"],
        f"{side}_vis_hand_known": src["hand_known"],
        f"{side}_vis_ambiguous": src["obj_ambiguous"] | src["hand_ambiguous"],
    }


def occlusion_previews(directory, cfg, destination):
    """Deterministic train/validation geometry overlays for annotation inspection."""
    import html
    from pathlib import Path
    from types import SimpleNamespace

    import cv2

    from hand_motion._core.data.arctic.objects import load_object_sequence
    from hand_motion._core.data import load_recording, load_sequence
    from hand_motion._core.geometry import project_joints_cam

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    gallery = []
    for path in sorted(Path(directory).glob("s*/*.npz")):
        recording = load_recording(path, cfg)
        if recording.split not in ("train", "val") or recording.object_occlusion_known is None:
            continue
        d = load_sequence(path)
        seq = SimpleNamespace(subject=recording.subject, name=recording.name)
        for t in sorted({0, len(recording.raw) // 2, len(recording.raw) - 1}):
            image = cv2.imread(str(recording.image_paths[t]))
            obj = load_object_sequence(
                seq,
                1,
                d["cam_R"][t : t + 1],
                d["cam_T"][t : t + 1],
                cfg,
                indices=d["annotation_indices"][t : t + 1],
            )
            if image is None:
                continue
            if obj is not None:
                pixels, depth = project_joints_cam(obj["verts"], recording.intrinsics)
                pixels, depth = pixels[0], depth[0]
                valid = np.isfinite(pixels).all(-1) & (depth > 0)
                surface = image.copy()
                polygons = [
                    pixels[f].round().astype(np.int32) for f in obj["faces"] if valid[f].all()
                ]
                cv2.fillPoly(surface, polygons, (0, 175, 255))
                image = cv2.addWeighted(image, 0.8, surface, 0.2, 0)
            for side in range(2):
                groups = occlusion_groups(recording, side)
                pixels, depth = project_joints_cam(
                    recording.gt[t : t + 1, side], recording.intrinsics
                )
                pixels, depth = pixels[0], depth[0]
                for j, pixel in enumerate(pixels):
                    if not np.isfinite(pixel).all() or depth[j] <= 0:
                        continue
                    color = (
                        (50, 50, 230)
                        if groups["object_occluded"][t, j]
                        else (210, 70, 180)
                        if groups["other_hand_occluded"][t, j]
                        else (70, 210, 70)
                        if groups["externally_clear"][t, j]
                        else (160, 160, 160)
                    )
                    cv2.circle(image, tuple(pixel.round().astype(int)), 4, color, -1, cv2.LINE_AA)
            caption = f"{recording.key} frame {recording.frame_indices[t]}"
            cv2.putText(image, caption, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(
                image,
                "red: object | purple: other hand | green: externally clear | gray: unknown",
                (10, image.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            filename = f"{recording.subject}_{recording.name}_{int(recording.frame_indices[t])}.jpg"
            cv2.imwrite(str(destination / filename), image)
            gallery.append(
                f'<figure><img src="{html.escape(filename)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            )
    (destination / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Occlusion geometry audit</title>'
        "<style>body{font:16px system-ui;max-width:1100px;margin:30px auto}img{max-width:100%}</style>"
        "<h1>External occlusion geometry audit</h1><p>Orange: projected articulated object. "
        "Points: GT joints, colored by external occlusion proxy. Internal-joint rays do not measure self-visibility.</p>"
        + "".join(gallery)
    )
    return destination / "index.html"
