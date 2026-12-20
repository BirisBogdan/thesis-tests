"""Energy benchmark: faster-whisper on Romanian (FLEURS ro test), repeated, idle-corrected.

What it does, per configuration (model x compute type) and per repeat:
  1. load the model (not measured) and transcribe one file as warm-up (not measured);
  2. let the machine settle (--cooldown-secs), then measure the idle CPU power for
     --idle-secs with the model loaded and nothing running;
  3. transcribe every file, measuring the CPU package energy with CodeCarbon;
  4. net energy = measured energy - idle power x transcription time.

The main metric is net CPU energy in Joules per second of audio (j_per_audio_s).
Repeats run in rounds (all configurations once, then all again, in a rotated order),
so slow drift of the machine (heat, background work) spreads over every configuration.

Every finished (configuration, repeat) is appended to results/energy_runs_<run>.csv at
once; --resume skips the ones already there, so an interrupted run can continue.
At the end it writes the mean +- std summary and the WER vs energy plot
(see summarize_energy.py, which can also be run on its own).

Examples
  python energy_benchmark.py --run pc-full                      # full test split, 3 repeats
  python energy_benchmark.py --run smoke --n 10 --repeats 2 --idle-secs 10 --models tiny
  python energy_benchmark.py --run pc-full --resume             # continue after a stop
"""
import argparse
import warnings
import csv
import ctypes
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import jiwer
import soundfile as sf
from codecarbon import OfflineEmissionsTracker
from faster_whisper import WhisperModel

warnings.filterwarnings("ignore", category=FutureWarning)

from baseline_whisper import HERE, load_audio, load_fleurs, load_folder, normalize

FIELDS = [
    "timestamp", "run", "machine", "tag", "dataset", "model", "compute_type", "device",
    "beam_size", "cpu_threads", "repeat", "n_files", "audio_s", "load_s",
    "idle_s", "idle_cpu_w", "transcribe_s", "rtf",
    "cpu_j", "cpu_net_j", "j_per_audio_s", "j_per_audio_s_gross", "avg_cpu_w",
    "ram_j_est", "wer", "cer", "cpu_power_source", "cpu_model",
]


def keep_awake(on: bool):
    """Stop Windows from sleeping during the run (no effect elsewhere)."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def new_tracker(name: str):
    return OfflineEmissionsTracker(
        country_iso_code="ROU", measure_power_secs=1, save_to_file=False,
        log_level="error", project_name=name)


def power_source(tracker) -> str:
    """How CodeCarbon gets the CPU power: windows_emi / intel_rapl = measured, else estimated."""
    for h in getattr(tracker, "_hardware", []):
        if type(h).__name__ == "CPU":
            return str(getattr(h, "_mode", "unknown"))
    return "unknown"


def measure(fn, name: str):
    """Run fn() under CodeCarbon. Returns (seconds, cpu_joules, ram_joules, result, tracker)."""
    tracker = new_tracker(name)
    tracker.start()
    t0 = time.perf_counter()
    result = fn()
    seconds = time.perf_counter() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    # CodeCarbon energies are in kWh; 1 kWh = 3.6e6 J
    return seconds, d.cpu_energy * 3.6e6, d.ram_energy * 3.6e6, result, tracker


def done_keys(csv_path: Path):
    if not csv_path.exists():
        return set()
    with csv_path.open(encoding="utf-8") as f:
        return {(r["model"], r["compute_type"], int(r["repeat"])) for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="name of this run, used in the file names")
    p.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    p.add_argument("--compute-types", nargs="+", default=["int8", "float32"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n", type=int, default=None, help="number of files (default: all)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--cpu-threads", type=int, default=0, help="0 = faster-whisper default")
    p.add_argument("--idle-secs", type=float, default=60)
    p.add_argument("--cooldown-secs", type=float, default=10)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--tag", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-estimated-power", action="store_true",
                   help="go on even if CodeCarbon only estimates the CPU power")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / f"energy_runs_{a.run}.csv"
    if csv_path.exists() and not a.resume:
        raise SystemExit(f"{csv_path} exists: pass --resume to continue it, or use another --run")
    skip = done_keys(csv_path) if a.resume else set()

    # Which power meter will CodeCarbon use? Measured (RAPL / Windows EMI) or a TDP guess?
    _, _, _, _, probe = measure(lambda: time.sleep(2), "probe")
    source = power_source(probe)
    cpu_model = getattr(probe.final_emissions_data, "cpu_model", "")
    print(f"CPU: {cpu_model}\nCPU power source: {source}")
    if source not in ("windows_emi", "intel_rapl", "intel_power_gadget") \
            and not a.allow_estimated_power:
        raise SystemExit("CodeCarbon only estimates the CPU power here (no RAPL/EMI). "
                         "Energy numbers would not be measured; stopping. "
                         "Use --allow-estimated-power to run anyway.")

    items = load_folder(a.data_dir, a.n or 10**9) if a.data_dir else load_fleurs(a.n, a.cache_dir)
    if not items:
        raise SystemExit("No audio found.")
    audio_s = sum(sf.info(str(w)).duration for w, _ in items)
    refs = [normalize(r) for _, r in items]
    audios = [load_audio(w) for w, _ in items]  # decoded before measuring
    print(f"{len(items)} files, {audio_s / 3600:.2f} h of audio")

    configs = [(m, ct) for m in a.models for ct in a.compute_types]
    keep_awake(True)
    try:
        for rep in range(1, a.repeats + 1):
            k = (rep - 1) % len(configs)
            for model_name, ct in configs[k:] + configs[:k]:  # rotated order per round
                if (model_name, ct, rep) in skip:
                    continue
                print(f"\n=== repeat {rep}/{a.repeats}: {model_name} / {ct} / {a.device} "
                      f"({datetime.now():%H:%M}) ===")
                t0 = time.perf_counter()
                try:
                    model = WhisperModel(model_name, device=a.device, compute_type=ct,
                                         cpu_threads=a.cpu_threads)
                except Exception as e:  # e.g. compute type not supported on this device
                    print(f"skipped: {e}")
                    continue
                load_s = time.perf_counter() - t0
                list(model.transcribe(audios[0], language="ro", beam_size=a.beam_size)[0])

                time.sleep(a.cooldown_secs)
                idle_s, idle_j, _, _, _ = measure(lambda: time.sleep(a.idle_secs), "idle")
                idle_w = idle_j / idle_s

                def transcribe_all():
                    hyps = []
                    for audio in audios:
                        segs, _ = model.transcribe(audio, language="ro", beam_size=a.beam_size)
                        hyps.append(normalize(" ".join(s.text for s in segs)))
                    return hyps

                run_s, cpu_j, ram_j, hyps, tr = measure(transcribe_all, f"{model_name}-{ct}")
                net_j = cpu_j - idle_w * run_s
                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "run": a.run, "machine": platform.node(), "tag": a.tag,
                    "dataset": str(a.data_dir) if a.data_dir else "fleurs_ro_test",
                    "model": model_name, "compute_type": ct, "device": a.device,
                    "beam_size": a.beam_size, "cpu_threads": a.cpu_threads, "repeat": rep,
                    "n_files": len(items), "audio_s": round(audio_s, 1),
                    "load_s": round(load_s, 2), "idle_s": round(idle_s, 1),
                    "idle_cpu_w": round(idle_w, 2), "transcribe_s": round(run_s, 2),
                    "rtf": round(run_s / audio_s, 4),
                    "cpu_j": round(cpu_j, 1), "cpu_net_j": round(net_j, 1),
                    "j_per_audio_s": round(net_j / audio_s, 4),
                    "j_per_audio_s_gross": round(cpu_j / audio_s, 4),
                    "avg_cpu_w": round(cpu_j / run_s, 2),
                    "ram_j_est": round(ram_j, 1),
                    "wer": round(jiwer.wer(refs, hyps), 4),
                    "cer": round(jiwer.cer(refs, hyps), 4),
                    "cpu_power_source": power_source(tr), "cpu_model": cpu_model,
                }
                new = not csv_path.exists()
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                if rep == 1:  # keep the transcripts once, for error analysis
                    hyp_path = a.out / f"hyps_{a.run}_{model_name}_{ct}.tsv"
                    with hyp_path.open("w", encoding="utf-8") as f:
                        f.write("file\treference\thypothesis\n")
                        for (wav, _), ref, hyp in zip(items, refs, hyps):
                            f.write(f"{wav.name}\t{ref}\t{hyp}\n")
                print(f"WER {row['wer']:.3f}  {run_s / 60:.1f} min  RTF {row['rtf']}  "
                      f"idle {idle_w:.1f} W  avg {row['avg_cpu_w']} W  "
                      f"net {row['j_per_audio_s']} J per audio second")
                del model
    finally:
        keep_awake(False)

    from summarize_energy import summarize
    summarize(csv_path)


if __name__ == "__main__":
    main()
