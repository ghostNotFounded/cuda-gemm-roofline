"""Plot profiles/roofline.csv on the RTX 3050 roofline.

Usage (from the repo root): python3 bench/plot_roofline.py
Writes docs/roofline.png (light) and docs/roofline-dark.png (dark).
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BW_GBS = 185.3       # measured with vec_add
PEAK_GFLOPS = 3900   # cuBLAS SGEMM on this GPU (practical FP32 ceiling)
PEAK_F16_GFLOPS = 14146  # cuBLAS FP16 GemmEx, FP32 accumulate (practical tensor-core ceiling)
CSV = "profiles/roofline.csv"

LABELS = {
    "gemm_01_naive": "1 naive",
    "gemm_02_coalesced": "2 coalesced",
    "gemm_03_smem": "3 smem tiled",
    "gemm_04_reg1d": "4 reg 1D",
    "gemm_05_reg2d": "5 reg 2D",
    "gemm_06_vec": "6 vectorized",
    "gemm_07_wmma": "7 tensor cores",
    "cublas_sgemm": "cuBLAS",
    "cublas_f16": "cuBLAS FP16",
    "vec_add": "vec_add",
}
# Label offsets in points, hand-placed so labels don't collide.
OFFSETS = {
    "gemm_01_naive": (8, -4), "gemm_02_coalesced": (8, -12), "gemm_03_smem": (8, 2),
    "gemm_04_reg1d": (8, -6), "gemm_05_reg2d": (8, -10), "gemm_06_vec": (-150, 26),
    "gemm_07_wmma": (8, -14), "cublas_sgemm": (10, -9), "cublas_f16": (10, -9), "vec_add": (8, -4),
}

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", series="#2a78d6"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", series="#3987e5"),
}


def load():
    rows = []
    with open(CSV) as f:
        for r in csv.DictReader(f):
            flops, nbytes, ms = float(r["flops"]), float(r["bytes"]), float(r["time_ms"])
            rows.append((r["kernel"], flops / nbytes, flops / (ms * 1e6)))
    return rows


def plot(rows, theme, path):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    xs = [10 ** (i / 20) for i in range(-40, 61)]  # 0.01 .. 1000 FLOP/byte
    roof = [min(PEAK_GFLOPS, BW_GBS * x) for x in xs]
    ax.plot(xs, roof, color=t["ink2"], linewidth=2, zorder=2)
    ridge = PEAK_GFLOPS / BW_GBS
    ax.axvline(ridge, color=t["axis"], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.03, BW_GBS * 0.03 * 1.6, f"DRAM {BW_GBS:g} GB/s", color=t["ink2"],
            rotation=33, fontsize=9)
    ax.text(260, PEAK_GFLOPS * 0.84, f"FP32 {PEAK_GFLOPS / 1000:g} TFLOP/s", color=t["ink2"], va="top",
            fontsize=9)
    roof16 = [min(PEAK_F16_GFLOPS, BW_GBS * x) for x in xs if BW_GBS * x >= PEAK_GFLOPS]
    ax.plot([x for x in xs if BW_GBS * x >= PEAK_GFLOPS], roof16, color=t["ink2"], linewidth=1.2,
            linestyle=(0, (5, 3)), zorder=2)
    ax.text(190, PEAK_F16_GFLOPS * 1.12, f"FP16 tensor {PEAK_F16_GFLOPS / 1000:.1f} TFLOP/s",
            color=t["ink2"], fontsize=9)
    ax.text(ridge * 1.08, 1.5, f"ridge {ridge:.0f} FLOP/byte", color=t["muted"], fontsize=8)

    steps = [r for r in rows if r[0].startswith("gemm_")]
    ax.plot([r[1] for r in steps], [r[2] for r in steps], color=t["series"], linewidth=1,
            alpha=0.5, zorder=3)
    for name, ai, gf in rows:
        if name.startswith("gemm_"):
            ax.scatter(ai, gf, s=46, color=t["series"], edgecolor=t["surface"], linewidth=2,
                       zorder=4)
        elif name.startswith("cublas"):
            ax.scatter(ai, gf, s=60, marker="D", facecolor="none", edgecolor=t["ink"],
                       linewidth=1.5, zorder=4)
        else:
            ax.scatter(ai, gf, s=46, facecolor="none", edgecolor=t["ink2"], linewidth=1.5,
                       zorder=4)
        leader = dict(arrowstyle="-", color=t["muted"], linewidth=0.8) if name == "gemm_06_vec" else None
        ax.annotate(LABELS.get(name, name), (ai, gf), textcoords="offset points",
                    xytext=OFFSETS.get(name, (8, 0)), color=t["ink"], fontsize=9,
                    va="center", arrowprops=leader)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 1000)
    ax.set_ylim(1, 50000)
    ax.set_xlabel("Arithmetic intensity (FLOP per DRAM byte)", color=t["ink2"])
    ax.set_ylabel("Performance (GFLOP/s)", color=t["ink2"])
    ax.set_title("GEMM, n = 4096, RTX 3050 Laptop\nsteps 1-6 FP32, step 7 FP16 in / FP32 accumulate; compute roofs are cuBLAS", color=t["ink"], loc="left",
                 fontsize=12)
    ax.grid(True, which="major", color=t["grid"], linewidth=0.6)
    ax.tick_params(colors=t["muted"], which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    data = load()
    plot(data, "light", "docs/roofline.png")
    plot(data, "dark", "docs/roofline-dark.png")
    for name, ai, gf in data:
        print(f"{name:20s} {ai:8.2f} FLOP/byte {gf:9.1f} GFLOP/s")
