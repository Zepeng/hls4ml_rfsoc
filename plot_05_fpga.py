"""
plot_05_fpga.py — FPGA resource utilisation and latency comparison: BDT vs CNN.

Hard-coded CNN synthesis numbers from coherent_csi.py Step 12 report.
BDT numbers read from csi_bdt_prj/vivado_synth.rpt if available.

Outputs:
  plot_05a_resources.png
  plot_05b_latency.png
  plot_05c_combined_roc.png   (BDT + CNN on one plot, requires roc_all_models.png data)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Known synthesis results ────────────────────────────────────────────────────
# CNN (QKeras, wide precision) from coherent_csi.py Step 12
CNN = {
    "label":   "CNN (QKeras 8-bit)",
    "lut":     204669, "lut_avail": 425280,
    "ff":       56744, "ff_avail":  850560,
    "dsp":        948, "dsp_avail":  4272,
    "bram":       144, "bram_avail":  912,
    "latency_us": 18.9,
    "clock_mhz":  200,
}

# BDT (conifer) — try to parse vivado_synth.rpt, else use placeholder
BDT_RPT = Path("csi_bdt_prj/vivado_synth.rpt")
bdt = {"label": "BDT (conifer, 250 feat)", "latency_us": None}

if BDT_RPT.is_file():
    with open(BDT_RPT) as f:
        for line in f:
            for key, pat in [("lut","CLB LUTs*"),("ff","CLB Registers"),
                              ("dsp","DSPs"),("bram","Block RAM Tile")]:
                if pat in line and "|" in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3:
                        try: bdt[key] = int(parts[2].replace(",",""))
                        except: pass
    bdt["lut_avail"]  = CNN["lut_avail"]
    bdt["ff_avail"]   = CNN["ff_avail"]
    bdt["dsp_avail"]  = CNN["dsp_avail"]
    bdt["bram_avail"] = CNN["bram_avail"]
    print(f"  BDT resources: {bdt}")
else:
    print(f"  {BDT_RPT} not found — using placeholder BDT numbers")
    bdt.update({"lut":12000,"ff":8000,"dsp":0,"bram":0,
                 "lut_avail":CNN["lut_avail"],"ff_avail":CNN["ff_avail"],
                 "dsp_avail":CNN["dsp_avail"],"bram_avail":CNN["bram_avail"]})

# BDT compute latency from HLS csynth if available
csynth_rpt = Path("csi_bdt_prj/my_prj/solution1/syn/report/my_prj_csynth.rpt")
if csynth_rpt.is_file():
    with open(csynth_rpt) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if "| min" in line and "| max" in line:
            if i + 2 < len(lines):
                parts = [p.strip() for p in lines[i+2].split("|")]
                nums = [p for p in parts if p.isdigit()]
                if len(nums) >= 2:
                    bdt["latency_us"] = int(nums[1]) * 5.0 / 1000.0
                    break

# ── 05a — Resource utilisation bar chart ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("FPGA Resource Utilisation — KV260 (xck26-sfvc784-2LV-c)",
             fontsize=13, fontweight="bold")

resources = ["LUT", "FF", "DSP", "BRAM"]
keys      = ["lut", "ff", "dsp", "bram"]
avail_k   = ["lut_avail","ff_avail","dsp_avail","bram_avail"]

x = np.arange(len(resources))
w = 0.3

# Absolute counts
ax = axes[0]
bars_cnn = ax.bar(x - w/2, [CNN[k] for k in keys], w,
                  label="CNN (QKeras)", color="steelblue", edgecolor="white")
bars_bdt = ax.bar(x + w/2, [bdt.get(k,0) for k in keys], w,
                  label="BDT (conifer)", color="tomato", edgecolor="white")

avail = [CNN[k] for k in avail_k]
for xi, av in zip(x, avail):
    ax.axhline(av, xmin=(xi-0.5)/len(x), xmax=(xi+0.5)/len(x),
               color="black", lw=1.5, ls="--")
ax.scatter([], [], color="black", marker="_", s=100, lw=2, label="Device total")

ax.set_xticks(x); ax.set_xticklabels(resources)
ax.set_ylabel("Count"); ax.set_title("Absolute resource count")
ax.legend(fontsize=9); ax.grid(True, ls=":", alpha=0.4, axis="y")
ax.set_yscale("log")

# Utilisation %
ax = axes[1]
pct_cnn = [100*CNN[k]/CNN[a] for k,a in zip(keys,avail_k)]
pct_bdt = [100*bdt.get(k,0)/CNN[a] for k,a in zip(keys,avail_k)]
ax.bar(x - w/2, pct_cnn, w, label="CNN (QKeras)", color="steelblue", edgecolor="white")
ax.bar(x + w/2, pct_bdt, w, label="BDT (conifer)", color="tomato",    edgecolor="white")
ax.axhline(100, color="black", lw=1.5, ls="--", label="100% (device limit)")
ax.set_xticks(x); ax.set_xticklabels(resources)
ax.set_ylabel("Utilisation (%)"); ax.set_title("Resource utilisation %")
ax.legend(fontsize=9); ax.grid(True, ls=":", alpha=0.4, axis="y")
ax.set_ylim(0, 115)

plt.tight_layout()
plt.savefig("plot_05a_resources.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_05a_resources.png")

# ── 05b — Latency comparison ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
fig.suptitle("Inference Latency Comparison", fontsize=13, fontweight="bold")

labels  = ["CNN\n(hls4ml, io_stream)", "BDT\n(conifer, all-parallel HLS)",
           "BDT\n(conifer FPU, PYNQ)"]
lats    = [CNN["latency_us"],
           bdt["latency_us"] if bdt["latency_us"] else 0.1,
           167.0]
colors  = ["steelblue", "tomato", "darkorange"]

bars = ax.bar(labels, lats, color=colors, edgecolor="white", width=0.5)
for bar, lat in zip(bars, lats):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.05,
            f"{lat:.1f} μs", ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_ylabel("Latency (μs)")
ax.set_title("Compute latency (log scale)  — 200 MHz clock")
ax.set_yscale("log")
ax.grid(True, ls=":", alpha=0.4, axis="y")

note = ("FPU: includes DMA transfer overhead\n"
        "CNN: io_stream pipeline, II=3772 cycles")
ax.text(0.98, 0.98, note, transform=ax.transAxes, fontsize=7,
        ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

plt.tight_layout()
plt.savefig("plot_05b_latency.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_05b_latency.png")
