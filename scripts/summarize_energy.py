"""Summarize an energy_runs_<run>.csv: mean +- std per configuration, and the WER vs energy plot.

  python summarize_energy.py results/energy_runs_pc-full.csv

Writes next to the input: energy_summary_<run>.csv, wer_vs_energy_<run>.png and .pdf.
std is the sample standard deviation over the repeats (ddof=1); with one repeat it is empty.
"""
import sys
from pathlib import Path

import pandas as pd

METRICS = ["j_per_audio_s", "j_per_audio_s_gross", "wer", "cer", "rtf",
           "idle_cpu_w", "avg_cpu_w", "cpu_net_j", "transcribe_s"]
MODEL_ORDER = ["tiny", "base", "small", "medium", "large-v3"]
# categorical slots 1-3 of the validated default palette (blue, orange, aqua), then more
MODEL_COLORS = {"tiny": "#257de0", "base": "#f47230", "small": "#00b894",
                "medium": "#f2a600", "large-v3": "#ee7fac"}


def summarize(csv_path: Path):
    csv_path = Path(csv_path)
    run = csv_path.stem.removeprefix("energy_runs_")
    df = pd.read_csv(csv_path)
    g = df.groupby(["model", "compute_type"], sort=False)
    out = g[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "repeats", g.size())
    out = out.reset_index()
    out["_o"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    out = out.sort_values(["_o", "compute_type"]).drop(columns="_o")
    summary_path = csv_path.with_name(f"energy_summary_{run}.csv")
    out.round(4).to_csv(summary_path, index=False)

    print(f"\n{'config':<16}{'n':>3}  {'J / audio s (net)':>20}  {'WER %':>13}  {'RTF':>15}  idle W")
    for _, r in out.iterrows():
        print(f"{r.model + ' ' + r.compute_type:<16}{r.repeats:>3}  "
              f"{r.j_per_audio_s_mean:>10.3f} +- {r.j_per_audio_s_std:<7.3f}  "
              f"{100 * r.wer_mean:>6.2f} +- {100 * r.wer_std:<4.2f}  "
              f"{r.rtf_mean:>7.4f} +- {r.rtf_std:<5.4f}  {r.idle_cpu_w_mean:.1f}")
    print(f"\nSummary: {summary_path}")
    plot(out, csv_path.with_name(f"wer_vs_energy_{run}"), df)
    return out


def plot(out: pd.DataFrame, stem: Path, raw: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for _, r in out.iterrows():
        color = MODEL_COLORS.get(r.model, "#6b6b6b")
        filled = r.compute_type == "int8"
        ax.errorbar(r.j_per_audio_s_mean, 100 * r.wer_mean,
                    xerr=r.j_per_audio_s_std if pd.notna(r.j_per_audio_s_std) else None,
                    yerr=100 * r.wer_std if pd.notna(r.wer_std) else None,
                    fmt="o" if filled else "s", ms=8, mew=2, color=color,
                    mfc=color if filled else "white", ecolor=color, elinewidth=1.2,
                    capsize=3, zorder=3)
        ax.annotate(f"{r.model} {r.compute_type}", (r.j_per_audio_s_mean, 100 * r.wer_mean),
                    xytext=(8, 6), textcoords="offset points", fontsize=9, color=ink)
    n_rep = int(out.repeats.max())
    n_files = int(raw.n_files.iloc[0])
    hours = raw.audio_s.iloc[0] / 3600
    ax.set_xlabel("Net CPU energy (J per second of audio, idle subtracted)", color=ink)
    ax.set_ylabel("WER (%)", color=ink)
    ax.set_title(f"faster-whisper on FLEURS ro test: accuracy vs energy\n"
                 f"{n_files} files, {hours:.2f} h audio, CPU, beam 5, "
                 f"mean ± std over {n_rep} repeats", fontsize=10, color=ink, loc="left")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ink2)
    ax.tick_params(colors=ink2)
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=MODEL_COLORS.get(m, ink2), label=m)
               for m in MODEL_ORDER if m in set(out.model)]
    handles += [Line2D([], [], marker="o", ls="", ms=8, color=ink2, label="int8"),
                Line2D([], [], marker="s", ls="", ms=8, mew=2, color=ink2, mfc="white",
                       label="float32")]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    print(f"Plot: {stem}.png (and .pdf)")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
