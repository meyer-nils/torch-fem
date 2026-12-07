"""Bundle the results for the plots of the docs. Usage: python benchmarks/plot.py"""

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
OUT = Path(__file__).parent.parent / "docs" / "images" / "benchmark" / "results.json"

# Problem id -> the result of each machine, as docs/javascripts/benchmarks.js reads it
grouped: dict[str, list[dict]] = {}
for file in sorted(RESULTS_DIR.glob("*.json")):
    ds = json.loads(file.read_text())
    grouped.setdefault(ds["problem"], []).append(ds)

OUT.write_text(json.dumps(grouped))
print(f"Saved {OUT}")
