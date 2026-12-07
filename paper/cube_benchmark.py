"""Plot the cube benchmark for the paper. Usage: python paper/cube_benchmark.py"""

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

RESULTS = Path(__file__).parent.parent / "benchmarks" / "results"
CM = 1 / 2.54

# Result files shown in the paper: laptop, desktop and workstation CPUs; GPUs
MACHINES = (
    "m1_pro_cpu",
    "i7_13700K_cpu",
    "threadripper_pro_9975",
    "rtx4060ti_cuda",
    "rtx5090_cuda",
    "a100_cuda",
)

# Match the JOSS template: New Computer Modern Sans, 9 pt captions, 13.22 cm figures
for name in ("NewCMSans10-Book.otf", "NewCMSans10-Bold.otf"):
    path = subprocess.run(["kpsewhich", name], capture_output=True, text=True)
    font_manager.fontManager.addfont(path.stdout.strip())
plt.rcParams.update({"font.family": "NewComputerModern Sans", "font.size": 9})

fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(13.22 * CM, 7 * CM))
for machine in MACHINES:
    ds = json.loads((RESULTS / f"cube_{machine}.json").read_text())
    gpu = ds["device"] == "cuda"
    dofs = [r["dofs"] for r in ds["rows"]]
    time = [r["setup_s"] + r["fwd_s"] + r["bwd_s"] for r in ds["rows"]]
    memory = [r["peak_vram_mb" if gpu else "peak_ram_mb"] / 1024 for r in ds["rows"]]
    style = {"marker": "o", "markersize": 3, "ls": "-" if gpu else "--"}
    label = f"{ds['hardware']} ({'GPU' if gpu else 'CPU'})"
    ax_t.loglog(dofs, time, **style)
    ax_m.loglog(dofs, memory, label=label, **style)

for ax, ylabel, ylim in (
    (ax_t, "Time (s)", (0.1, 100)),
    (ax_m, "Peak memory (GB)", (0.1, 100)),
):
    ax.set_xlabel("Degrees of freedom")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1.5e4, 1.2e7)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
    ax.grid(True, which="major", alpha=0.25)
# The legend fills column by column, so interleave to put CPUs and GPUs in one row each
handles, labels = ax_m.get_legend_handles_labels()
order = [i + j for i in range(3) for j in (0, 3)]
fig.legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    fontsize=8,
    frameon=False,
    ncols=3,
    loc="lower center",
)

fig.tight_layout(pad=0.2, rect=(0, 0.15, 1, 1))
fig.savefig(Path(__file__).parent / "cube_benchmark.png", dpi=300)
