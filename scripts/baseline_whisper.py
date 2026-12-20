"""Baseline: faster-whisper on Romanian audio. Measures time, energy (CodeCarbon) and WER.

Examples
  python baseline_whisper.py --models tiny base small --compute-types int8 float32 --n 50
  python baseline_whisper.py --models small large-v3 --device cuda --compute-types int8_float16 float16
  python baseline_whisper.py --data-dir my_audio      (folder with x.wav + x.txt pairs)

Without --data-dir it downloads the Romanian test split of FLEURS (read speech, ~0.3 GB).
Results are appended to results/baseline_results.csv, one row per (model, compute type).
"""
import argparse
import csv
import platform
import re
import tarfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import jiwer
import soundfile as sf
from codecarbon import OfflineEmissionsTracker
from faster_whisper import WhisperModel

# project root (Licenta/): data/ and results/ live there, scripts/ holds the code
HERE = Path(__file__).resolve().parent.parent


def normalize(text: str) -> str:
    """Lowercase, old cedilla letters -> correct comma letters, drop punctuation."""
    text = unicodedata.normalize("NFC", text.lower())
    text = text.replace("ş", "ș").replace("ţ", "ț")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def load_fleurs(n: int, cache_root: Path):
    from huggingface_hub import hf_hub_download

    cache = cache_root / "fleurs_ro"
    audio_dir = cache / "test"
    tsv = hf_hub_download("google/fleurs", "data/ro_ro/test.tsv", repo_type="dataset")
    if not audio_dir.exists():
        tar = hf_hub_download("google/fleurs", "data/ro_ro/audio/test.tar.gz", repo_type="dataset")
        cache.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(cache, filter="data")
    items, seen = [], set()
    for line in Path(tsv).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        wav = audio_dir / parts[1]
        if wav.exists() and parts[1] not in seen:
            seen.add(parts[1])
            items.append((wav, parts[2]))
    items.sort(key=lambda x: x[0].name)  # same files on every machine
    return items[:n]


def load_audio(wav: Path):
    """16 kHz files are read with soundfile (no ffmpeg/PyAV needed); others go by path."""
    data, sr = sf.read(str(wav), dtype="float32")
    if sr != 16000:
        return str(wav)
    return data.mean(axis=1) if data.ndim > 1 else data


def load_folder(folder: Path, n: int):
    items = []
    for wav in sorted(folder.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if txt.exists():
            items.append((wav, txt.read_text(encoding="utf-8").strip()))
    return items[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    p.add_argument("--compute-types", nargs="+", default=["int8", "float32"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--n", type=int, default=50, help="number of audio files")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=HERE / "data",
                   help="where the downloaded FLEURS audio is unpacked")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--tag", default="", help="free label, e.g. laptop-on-battery")
    a = p.parse_args()

    items = load_folder(a.data_dir, a.n) if a.data_dir else load_fleurs(a.n, a.cache_dir)
    if not items:
        raise SystemExit("No audio found.")
    audio_s = sum(sf.info(str(w)).duration for w, _ in items)
    refs = [normalize(r) for _, r in items]
    audios = [load_audio(w) for w, _ in items]  # decoded before measuring
    print(f"{len(items)} files, {audio_s / 60:.1f} min of audio")

    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / "baseline_results.csv"
    fields = ["timestamp", "machine", "tag", "dataset", "model", "compute_type", "device",
              "beam_size", "n_files", "audio_s", "load_s", "transcribe_s", "rtf",
              "wer", "cer", "energy_wh", "wh_per_audio_hour", "cpu_wh", "gpu_wh", "ram_wh",
              "co2_g", "power_source"]
    new = not csv_path.exists()

    for model_name in a.models:
        for ct in a.compute_types:
            print(f"\n=== {model_name} / {ct} / {a.device} ===")
            t0 = time.perf_counter()
            try:
                model = WhisperModel(model_name, device=a.device, compute_type=ct)
            except Exception as e:  # e.g. compute type not supported on this device
                print(f"skipped: {e}")
                continue
            load_s = time.perf_counter() - t0
            # warm-up, not measured
            list(model.transcribe(audios[0], language="ro", beam_size=a.beam_size)[0])

            tracker = OfflineEmissionsTracker(
                country_iso_code="ROU", measure_power_secs=1, save_to_file=False,
                log_level="error", project_name=f"{model_name}-{ct}")
            tracker.start()
            t0 = time.perf_counter()
            hyps = []
            for audio in audios:
                segs, _info = model.transcribe(audio, language="ro", beam_size=a.beam_size)
                hyps.append(normalize(" ".join(s.text for s in segs)))
            transcribe_s = time.perf_counter() - t0
            co2_kg = tracker.stop()
            d = tracker.final_emissions_data

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "machine": platform.node(), "tag": a.tag,
                "dataset": str(a.data_dir) if a.data_dir else "fleurs_ro_test",
                "model": model_name, "compute_type": ct, "device": a.device,
                "beam_size": a.beam_size, "n_files": len(items),
                "audio_s": round(audio_s, 1), "load_s": round(load_s, 2),
                "transcribe_s": round(transcribe_s, 2),
                "rtf": round(transcribe_s / audio_s, 4),
                "wer": round(jiwer.wer(refs, hyps), 4),
                "cer": round(jiwer.cer(refs, hyps), 4),
                "energy_wh": round(d.energy_consumed * 1000, 4),
                "wh_per_audio_hour": round(d.energy_consumed * 1000 / (audio_s / 3600), 3),
                "cpu_wh": round(d.cpu_energy * 1000, 4),
                "gpu_wh": round(d.gpu_energy * 1000, 4),
                "ram_wh": round(d.ram_energy * 1000, 4),
                "co2_g": round((co2_kg or 0) * 1000, 4),
                "power_source": f"cpu:{getattr(d, 'cpu_model', '')} gpu:{getattr(d, 'gpu_model', '')}",
            }
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new:
                    w.writeheader()
                    new = False
                w.writerow(row)
            print(f"WER {row['wer']:.3f}  time {transcribe_s:.1f}s  RTF {row['rtf']}  "
                  f"energy {row['energy_wh']} Wh")
            del model

    print(f"\nSaved to {csv_path}")


if __name__ == "__main__":
    main()
