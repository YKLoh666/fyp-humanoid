"""Print checkpoint selections straight from the frozen policy files (no selections.csv needed).

    uv run python scripts/print_selections.py
selections.csv is written only at the very end of scripts/06_cross_subject.py, so it is missing if that
run was interrupted, predates the line, or used a different WORK_DIR. policy.json files always exist.
"""
import json

import pandas as pd

from hand_motion._core.config import Config

work = Config().work_dir
rows = []
for path in sorted(work.glob("**/policy.json")):
    policy = json.loads(path.read_text())
    for stage, chosen in policy.get("stages", {}).items():
        rows.append({
            "policy": str(path.relative_to(work)),
            "stage": stage,
            "epoch": chosen["epoch"],
            "epochs_trained": chosen["epochs_trained"],
            "initializer_selected": chosen["initialization_selected"],
        })
print(pd.DataFrame(rows).to_string(index=False) if rows else f"no policy.json under {work.resolve()}")