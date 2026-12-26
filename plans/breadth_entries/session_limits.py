"""Optional cooperative stop guard for this study's long local batches."""
from pathlib import Path
import os
import time


def guard():
    deadline=os.environ.get("PA_DEADLINE")
    if deadline and (time.time()>=float(deadline) or
                     (Path(__file__).resolve().parents[2]/"runtime_layer/reports/breadth_entries_20261127"/("stop-"+deadline)).exists()):
        raise SystemExit("Study time limit")
