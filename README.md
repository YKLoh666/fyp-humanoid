# FYP Humanoid

Developer guide for the hand-pose evaluation pipeline used by this repository.
The project runs hand detectors on videos or ARCTIC image sequences, stores
frame-aligned predictions, and evaluates them against ARCTIC ground truth.

## Repository map

```text
.
├── src/fyp_humanoid/          Reusable Python package
│   ├── core.py                Shared hand labels and skeleton connectivity
│   ├── detection.py           Detection data models
│   ├── estimator.py           Backend-agnostic frame-by-frame estimator
│   ├── video.py               Video input and frame iteration
│   ├── sequence.py            Cached prediction sequences and metadata
│   ├── normalization.py       Palm-frame and WiLoR coordinate normalization
│   ├── visualization.py       Skeleton overlay rendering
│   ├── pipeline.py            Compatibility exports for the public pipeline API
│   ├── backends/
│   │   ├── base.py            Backend protocol/base abstractions
│   │   ├── wilor.py           WiLoR adapter
│   │   └── mediapipe.py       MediaPipe adapter
│   ├── arctic/
│   │   ├── paths.py           ARCTIC directory and file conventions
│   │   ├── dataset.py         Dataset and image-sequence loading
│   │   ├── images.py          ARCTIC image access
│   │   ├── coordinates.py     Crop, camera, and coordinate conversions
│   │   ├── core.py            ARCTIC data structures
│   │   └── diagnostics.py     Reprojection and data diagnostics
│   └── evaluation/
│       ├── core.py            Evaluation result structures and orchestration
│       ├── metrics.py         Hand-pose metrics
│       ├── diagnostics.py     Evaluation diagnostics
│       ├── relift.py          Intrinsic relifting utilities
│       ├── bootstrap.py       Bootstrap aggregation
│       └── reports.py         Human- and machine-readable reports
├── scripts/                   Reproducible command-line workflows
│   ├── inspect_arctic.py      List ARCTIC sequences and metadata
│   ├── run_wilor.py           Run WiLoR and save a prediction cache
│   ├── evaluate_sequence.py  Evaluate one prediction cache
│   └── evaluate_all.py        Evaluate multiple caches and summarize them
├── tests/                     Focused unit tests
├── tools/                     Developer inspection utilities
│   └── arctic_explorer.py    Interactive/utility ARCTIC exploration
├── notebooks/                 Short demonstrations and exploratory work
│   └── arctic_demo.ipynb     Small WiLoR-on-ARCTIC demonstration
├── third_party/arctic/        ARCTIC checkout/submodule (external code)
├── data/                      Local input videos and datasets (ignored)
├── models/                    Local model weights (ignored)
├── runs/                      Local prediction caches (ignored)
├── results/                   Local rendered outputs and reports (ignored)
├── pyproject.toml             Dependencies, packaging, Ruff, and pytest config
└── uv.lock                   Locked development environment
```

The old `hand/` package and root `main.ipynb` are legacy paths being removed as
part of the package reorganization. New code belongs under `src/`, and new
repeatable workflows belong under `scripts/`.

## How the pieces fit together

The normal execution path is:

1. `Video` or `ArcticDataset`/`ImageSequence` supplies frames.
2. A backend (`WiLoRBackend` or `MediaPipeBackend`) converts each frame into
   detection objects.
3. `HandEstimator` runs the backend and builds a `HandSequence`.
4. A normalizer, usually `WiLoRNormalizer`, puts detections into the coordinate
   convention expected by the evaluator.
5. `HandSequence.save()` writes a cache under `runs/`.
6. `ArcticDataset` loads the matching ground truth.
7. `evaluation.evaluate()` compares prediction and truth; `reports.py` formats
   the result and `summarize()` aggregates multiple sequences.

Important boundary: detection backends should produce detection data, while
dataset-specific frame mapping and evaluation logic belongs in `arctic/` and
`evaluation/`. This keeps the detector usable with both videos and ARCTIC.

## Local setup

The project currently targets Linux and Python 3.10:

```bash
uv sync
```

The dependency set includes PyTorch, WiLoR, MediaPipe, OpenCV, SciPy, and
supporting scientific packages. PyTorch and torchvision are resolved from the
CUDA 11.7 package index configured in `pyproject.toml`.

ARCTIC is an external dependency. Initialize the submodule and make its data
available locally:

```bash
git submodule update --init --recursive
```

The loaders expect the ARCTIC data root to contain the usual
`data/arctic_data/data` layout. Pass the directory containing the ARCTIC
`cropped_images`, `annotations`, and related data as `arctic_root` to the
scripts. Large ARCTIC data files are intentionally ignored by Git.

Model weights, videos, prediction caches, and rendered results are local
artifacts. Keep them in `models/`, `data/`, `runs/`, or `results/`; do not add
them to the source tree or commit them.

## Reproducible workflows

Inspect the available ARCTIC sequences:

```bash
uv run python scripts/inspect_arctic.py /path/to/arctic/data
uv run python scripts/inspect_arctic.py /path/to/arctic/data \
  --sequence s02/laptop_use_01
```

Run WiLoR on a video:

```bash
uv run python scripts/run_wilor.py \
  data/handover.mp4 \
  runs/handover_wilor
```

Run WiLoR on an ARCTIC image directory. When the path is inside
`cropped_images`, the script derives ARCTIC frame IDs from the dataset metadata:

```bash
uv run python scripts/run_wilor.py \
  /path/to/arctic/data/cropped_images/s02/laptop_use_01/0 \
  runs/s02_laptop_wilor
```

Useful options for `run_wilor.py` are `--confidence`, `--device`, and
`--mirrored`.

Evaluate one cache:

```bash
uv run python scripts/evaluate_sequence.py \
  runs/s02_laptop_wilor \
  /path/to/arctic/data \
  s02/laptop_use_01
```

`evaluate_sequence.py` accepts `--split`, `--view`, `--min-confidence`, and
`--scale`.

Evaluate a batch. The sequence list contains one
`<subject>/<sequence>` per line; blank lines and lines beginning with `#` are
ignored:

```bash
uv run python scripts/evaluate_all.py \
  runs \
  /path/to/arctic/data \
  sequences.txt \
  --output results/summary.json
```

Batch cache names are formed by replacing `/` in the sequence name with `_`,
for example `s02/laptop_use_01` maps to `runs/s02_laptop_use_01`.

## Development commands

Run the focused test suite and static checks:

```bash
uv run pytest
uv run ruff check .
```

Get command help without running a pipeline:

```bash
uv run python scripts/inspect_arctic.py --help
uv run python scripts/run_wilor.py --help
uv run python scripts/evaluate_sequence.py --help
uv run python scripts/evaluate_all.py --help
```

Tests are organized by behavior:

- `test_frame_mapping.py`: video/image to ARCTIC frame alignment.
- `test_coordinates.py`: coordinate conversion round trips.
- `test_metrics.py`: evaluation metrics and aggregation.
- `test_pipeline.py`: estimator/backend integration and cache behavior.

The notebook in `notebooks/` is for quick inspection only. Put experiments
that need to be rerun or reviewed in a script, and keep reusable behavior in
the package.

## Where to make changes

| If you need to change... | Start here |
| --- | --- |
| A detector or model integration | `src/fyp_humanoid/backends/` |
| Frame iteration or video input | `src/fyp_humanoid/video.py` |
| Prediction serialization or frame metadata | `src/fyp_humanoid/sequence.py` |
| Coordinate conventions or normalization | `src/fyp_humanoid/normalization.py`, `src/fyp_humanoid/arctic/coordinates.py` |
| ARCTIC paths, images, or annotations | `src/fyp_humanoid/arctic/` |
| Metrics or evaluation outputs | `src/fyp_humanoid/evaluation/` |
| A repeatable experiment or batch job | `scripts/` |
| A visualization or manual data inspection tool | `src/fyp_humanoid/visualization.py`, `tools/` |
| Regression coverage | `tests/` |
| Dependencies, Python version, or tool configuration | `pyproject.toml` |

Not-yet-implemented research directions include MonST3R camera/depth
integration, world-space refinement, and alternative geometry backbones. Do
not add placeholder modules for these until their interfaces and behavior are
defined.
