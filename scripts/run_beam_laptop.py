"""Beam size benchmark on the laptop: beam 5 vs beam 1 (greedy), small + medium int8.

Put this file next to energy_benchmark.py and run:
  python run_beam_laptop.py                  # full batch: 3 repeats x 2 models x 2 beams
  python run_beam_laptop.py --smoke          # 5-minute test with tiny, checks the power meter
  python run_beam_laptop.py --summary-only   # only rebuild the summary from the CSVs

It calls energy_benchmark.py once per (repeat, beam size), with --resume, so:
  * repeats run in rounds and the beam order alternates each round
    (5,1 / 1,5 / 5,1), so laptop heat and background drift hit both beams equally;
  * if it stops (crash, sleep, Ctrl+C), just run the same command again:
    every finished (model, repeat) is kept and skipped.

Output, in ../results/laptop-beam/:
  energy_runs_laptop-beam5.csv, energy_runs_laptop-beam1.csv   raw runs (one row per repeat)
  beam_summary_laptop.csv                                      mean +- std per model x beam,
                                                               plus energy saved and WER change vs beam 5
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE / "energy_benchmark.py"
OUT = HERE.parent / "results" / "laptop-beam"
METRICS = ["j_per_audio_s", "j_per_audio_s_gross", "wer", "cer", "rtf",
           "transcribe_s", "idle_cpu_w", "avg_cpu_w"]


def run_round(prefix, rep, beams, models, extra):
    for beam in beams:
        cmd = [sys.executable, str(BENCH), "--run", f"{prefix}-beam{beam}",
               "--models", *models, "--compute-types", "int8",
               "--beam-size", str(beam), "--repeats", str(rep), "--resume",
               "--out", str(OUT), *extra]
        print(f"\n##### round {rep}, beam {beam}: {' '.join(cmd[1:])}", flush=True)
        subprocess.run(cmd, check=True)


def summary(prefix):
    files = sorted(OUT.glob(f"energy_runs_{prefix}-beam*.csv"))
    if not files:
        raise SystemExit("no results yet")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    g = df.groupby(["model", "compute_type", "beam_size"])
    s = g[METRICS].agg(["mean", "std"])
    s.columns = [f"{m}_{k}" for m, k in s.columns]
    s.insert(0, "repeats", g.size())
    s = s.reset_index()
    # change vs beam 5 of the same model, on this laptop
    ref = s[s.beam_size == 5].set_index(["model", "compute_type"])
    def vs5(r, col):
        key = (r.model, r.compute_type)
        return r[col] / ref.loc[key, col] - 1 if key in ref.index else float("nan")
    s["energy_change_vs_beam5_pct"] = s.apply(lambda r: 100 * vs5(r, "j_per_audio_s_mean"), axis=1)
    s["time_change_vs_beam5_pct"] = s.apply(lambda r: 100 * vs5(r, "transcribe_s_mean"), axis=1)
    s["wer_change_vs_beam5_pp"] = s.apply(
        lambda r: 100 * (r.wer_mean - ref.loc[(r.model, r.compute_type), "wer_mean"])
        if (r.model, r.compute_type) in ref.index else float("nan"), axis=1)
    order = {"tiny": 0, "base": 1, "small": 2, "medium": 3, "large-v3": 4}
    s = s.sort_values(["model", "beam_size"], key=lambda c: c.map(order) if c.name == "model" else -c)
    path = OUT / f"beam_summary_{prefix}.csv"
    s.round(4).to_csv(path, index=False)

    print(f"\nCPU: {df.cpu_model.iloc[0]}   power source: {df.cpu_power_source.iloc[0]}")
    print(f"{'model':<8}{'beam':>5}{'n':>3}  {'J/audio s (net)':>18}  {'WER %':>13}"
          f"  {'RTF':>7}  {'energy':>8}  {'WER':>8}")
    for _, r in s.iterrows():
        print(f"{r.model:<8}{r.beam_size:>5}{r.repeats:>3}  "
              f"{r.j_per_audio_s_mean:>8.3f} +- {r.j_per_audio_s_std:<6.3f}  "
              f"{100 * r.wer_mean:>6.2f} +- {100 * r.wer_std:<4.2f}  {r.rtf_mean:>7.4f}  "
              f"{r.energy_change_vs_beam5_pct:>+7.1f}%  {r.wer_change_vs_beam5_pp:>+6.2f}pp")
    print(f"\nSummary: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--models", nargs="+", default=["small", "medium"])
    p.add_argument("--beams", nargs="+", type=int, default=[5, 1])
    p.add_argument("--smoke", action="store_true", help="quick test: tiny, 10 files, 1 repeat")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()

    if not BENCH.exists():
        raise SystemExit(f"put this file next to energy_benchmark.py ({BENCH} not found)")
    prefix, extra, models, repeats = "laptop", [], a.models, a.repeats
    if a.smoke:
        prefix, models, repeats = "laptop-smoke", ["tiny"], 1
        extra = ["--n", "10", "--idle-secs", "10", "--cooldown-secs", "3"]

    if not a.summary_only:
        for rep in range(1, repeats + 1):
            beams = a.beams if rep % 2 else a.beams[::-1]  # 5,1 / 1,5 / 5,1
            run_round(prefix, rep, beams, models, extra)
    summary(prefix)


if __name__ == "__main__":
    main()
