"""Plot the cube benchmark for the paper. Usage: python paper/cube_benchmark.py"""

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

RESULTS = Path(__file__).parent.parent / "benchmarks" / "results"
CM = 1 / 2.54

# Result file -> color: CPUs in oranges and GPUs in blues, each darker with speed
MACHINES = {
    "i7_13700K_cpu": "#fdae6b",
    "m1_pro_cpu": "#f16913",
    "threadripper_pro_9975": "#a63603",
    "rtx4060ti_cuda": "#a6cee3",
    "rtx5090_cuda": "#5aa5d6",
    "a100_cuda": "#2171b5",
    "h200_cuda": "#08306b",
}
# Memory of a GPU in GB, where its line has to end
VRAM = {"rtx4060ti_cuda": 16, "rtx5090_cuda": 32, "a100_cuda": 80}

# Match the JOSS template: New Computer Modern Sans, 9 pt captions, 13.22 cm figures
for name in ("NewCMSans10-Book.otf", "NewCMSans10-Bold.otf"):
    path = subprocess.run(["kpsewhich", name], capture_output=True, text=True)
    font_manager.fontManager.addfont(path.stdout.strip())
plt.rcParams.update({"font.family": "NewComputerModern Sans", "font.size": 9})

fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(13.22 * CM, 7 * CM))
handles = {False: [], True: []}
for machine, color in MACHINES.items():
    ds = json.loads((RESULTS / f"cube_{machine}.json").read_text())
    gpu = ds["device"] == "cuda"
    dofs = [r["dofs"] for r in ds["rows"]]
    time = [r["setup_s"] + r["fwd_s"] + r["bwd_s"] for r in ds["rows"]]
    memory = [r["peak_vram_mb" if gpu else "peak_ram_mb"] / 1024 for r in ds["rows"]]
    style = {"marker": "o", "markersize": 3, "ls": "-" if gpu else ":"}
    handles[gpu] += ax_t.loglog(dofs, time, color=color, label=ds["hardware"], **style)
    # Memory depends on the problem, not the machine: one line style per device class
    ax_m.loglog(dofs, memory, color="0.3", **style)
    if machine in VRAM:
        ax_m.axhline(VRAM[machine], color=color, lw=1)
        ax_m.annotate(
            f"{VRAM[machine]} GB",
            (0.03, VRAM[machine]),
            xycoords=("axes fraction", "data"),
            xytext=(0, -1.5),
            textcoords="offset points",
            va="top",
            fontsize=7,
            color=color,
        )

for ax, ylabel, ylim in (
    (ax_t, "Time (s)", (0.01, 100)),
    (ax_m, "Peak memory (GB)", (0.1, 100)),
):
    ax.set_xlabel("Degrees of freedom")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1e4, 1.2e7)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
    ax.grid(True, which="major", alpha=0.25)

# The benchmark problem, in the empty corner of the memory plot
inset = ax_m.inset_axes((0.59, 0.1, 0.38, 0.38))
inset.imshow(plt.imread(Path(__file__).parent / "cube_model.png"))
inset.axis("off")
inset.set_title("2187 DOFs", y=-0.3, fontsize=7)

# One centered legend row per device class: CPUs above GPUs
for gpu, y in ((False, 0.075), (True, 0.0)):
    fig.legend(
        handles=handles[gpu],
        fontsize=8,
        frameon=False,
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
    )

fig.tight_layout(pad=0.2, rect=(0, 0.15, 1, 1))
fig.savefig(Path(__file__).parent / "cube_benchmark.png", dpi=300)
