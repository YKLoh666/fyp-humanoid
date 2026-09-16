# FYP Humanoid

## MANO to Dex5 Retargeting

The Dex5 retargeting entry point is `dex5_retargeting.py`. It implements this path:

```text
Human MANO mesh or vertices
  -> palm pose and five fingertip positions
  -> morphology-aware fingertip optimizer using the uploaded Dex5 URDF
  -> 16-element Dex5 q_ref
```

The uploaded URDFs are expected at:

- `assets/robots/Dex5-URDF-R.urdf`
- `assets/robots/Dex5-URDF-L.urdf`

Run a synthetic smoke test with the right hand:

```powershell
D:/Python313/python.exe .\dex5_retargeting.py --urdf .\assets\robots\Dex5-URDF-R.urdf --steps 250
```

Run with a MANO OBJ frame from HRDexDB:

```powershell
D:/Python313/python.exe .\dex5_retargeting.py --urdf .\assets\robots\Dex5-URDF-R.urdf --mano-obj <path-to-mano-frame.obj>
```

The output `q_ref` is ordered by the resolved Dex5 command joints:

```text
thumb:  joint ids 11, 12, 13, 14
index:  joint ids 21, 22, 23
middle: joint ids 31, 32, 33
ring:   joint ids 41, 42, 43
little: joint ids 51, 52, 53
```

For the four non-thumb fingers, the final URDF joint (`24`, `34`, `44`, `54`) is treated as passive and set inside FK as `0.85 * PIP` rather than included in the 16-element command vector.

## MuJoCo Dex5 q_ref Test

Use `mujoco_dex5_qref_test.py` to load either Dex5 URDF in MuJoCo and apply a 16-element `q_ref`. The script creates a temporary MuJoCo-safe copy of the URDF with simple sphere geoms, so it works even when the referenced STL mesh folder is not present.

Generate a synthetic retargeted `q_ref` and apply it to the right hand:

```powershell
D:/Python313/python.exe .\mujoco_dex5_qref_test.py --urdf .\assets\robots\Dex5-URDF-R.urdf
```

Apply an explicit command vector:

```powershell
D:/Python313/python.exe .\mujoco_dex5_qref_test.py --urdf .\assets\robots\Dex5-URDF-R.urdf --q-ref "[0,0,0.5,0.4,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5]"
```

Open the interactive MuJoCo viewer:

```powershell
D:/Python313/python.exe .\mujoco_dex5_qref_test.py --urdf .\assets\robots\Dex5-URDF-R.urdf --viewer
```

## OakInk MANO Grasp Playback

`retargeter\oakink_to_dex5.py` loads one OakInk `hand_param.pkl` record,
reconstructs its 778 MANO vertices, computes one 16-element Dex5 `q_ref`,
and optionally applies that pose in MuJoCo:

```powershell
python .\retargeter\oakink_to_dex5.py `
  --oakink-hand <path-to-hand_param.pkl> `
  --mano-root <path-to-mano-model-folder> `
  --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf `
  --viewer
```

Use `--show-keys` first if the pickle uses different parameter key names.
This entry point visualizes a single record; use
`hrdexdb_mano_retarget_mujoco.py` for a sequence of extracted MANO frames.

Install the MANO backend with:

```powershell
python -m pip install smplx
```

## HRDexDB MANO Sequence Playback

Use `hrdexdb_mano_retarget_mujoco.py` with MANO grasping sequences extracted from `HRDexDB/HRDexDB`. The input can be a folder of `.obj`, `.npy`, `.npz`, or `.json` frames, or a single array file shaped like `(frames, vertices, 3)`.

Retarget and animate one extracted MANO sequence on Dex5:

```powershell
D:/Python313/python.exe .\hrdexdb_mano_retarget_mujoco.py --mano-sequence <path-to-extracted-hrdexdb-mano-sequence> --steps 80 --viewer
```

Retarget and animate both hands in one MuJoCo scene:

```powershell
D:/Python313/python.exe .\hrdexdb_mano_retarget_mujoco.py --both --mano-sequence <path-to-right-mano-sequence> --left-mano-sequence <path-to-left-mano-sequence> --steps 80 --viewer
```

For a quick check, limit frames and save the generated Dex5 command sequence:

```powershell
D:/Python313/python.exe .\hrdexdb_mano_retarget_mujoco.py --mano-sequence <path-to-extracted-hrdexdb-mano-sequence> --max-frames 20 --steps 20 --save-q-ref .\logs\hrdexdb_dex5_q_refs.npy
```
