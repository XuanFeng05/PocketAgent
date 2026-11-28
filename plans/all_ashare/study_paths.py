import os
from pathlib import Path


R = Path(__file__).resolve().parents[2]
J = Path(os.environ.get("POCKETAGENT_STUDY_OUTPUT", R / "runtime_layer/reports/all_ashare_20261129"))
J.mkdir(parents=True, exist_ok=True)
