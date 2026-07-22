import argparse
import csv
import logging
import os
import platform
import re
import time
import unicodedata
import warnings
from contextlib import redirect_stdout

import pandas as pd
import soundfile as sf
import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.CRITICAL)

MODEL_ALIASES = {
    "whisper-small-yoruba": "LyngualLabs/whisper-small-yoruba",
}

REVERSE_ALIASES = {v: k for k, v in MODEL_ALIASES.items()}


def resolve_model(name):
    return MODEL_ALIASES.get(name, name)


def display_name(name):
    if name in MODEL_ALIASES:
        return name
    if name in REVERSE_ALIASES:
        return REVERSE_ALIASES[name]
    return name


class StderrSuppressor:
    def __init__(self):
        self._original = None
        self._suppressed = False

    def suppress(self):
        if not self._suppressed:
            self._original = os.dup(2)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
            self._suppressed = True

    def restore(self):
        if self._suppressed:
            os.dup2(self._original, 2)
            os.close(self._original)
            self._suppressed = False


stderr_ctrl = StderrSuppressor()


def transcribe_whisper(model, wav_path, language=None):
    from io import StringIO

    with redirect_stdout(StringIO()):
        stderr_ctrl.suppress()
        try:
            result = model.transcribe(
                wav_path,
                language=language,
                verbose=False,
                task="transcribe",
            )
        finally:
            stderr_ctrl.restore()
    return result["text"].strip()


def transcribe_hf(pipe, wav_path):
    from io import StringIO

    with redirect_stdout(StringIO()):
        stderr_ctrl.suppress()
        try:
            result = pipe(wav_path)
        finally:
            stderr_ctrl.restore()
    return result["text"].strip()


def detect_device():
    if platform.system() == "Darwin":
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def load_transcripts(tsv_path):
    transcripts = {}
    with open(tsv_path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            filename = row[0]
            text = row[2]
            transcripts[filename] = text.strip()
    return transcripts


def get_audio_duration(wav_path):
    with sf.SoundFile(wav_path) as f:
        duration = len(f) / f.samplerate
    return duration


def load_model(model_name, device=None):
    full_name = resolve_model(model_name)
    if "/" in full_name:
        from transformers import pipeline

        hf_device = f"mps:{0}" if device == "mps" else (0 if device == "cuda" else -1)
        print(f"Loading HF model {display_name(model_name)} on {device}...")
        stderr_ctrl.suppress()
        try:
            pipe = pipeline(
                "automatic-speech-recognition",
                model=full_name,
                device=hf_device,
            )
        finally:
            stderr_ctrl.restore()
        return "hf", pipe
    else:
        import whisper

        whisper_device = "cpu" if device == "mps" else (device or "cpu")
        note = f" (Whisper -> CPU)" if device == "mps" else ""
        print(f"Loading Whisper {model_name} on {whisper_device}{note}...")
        stderr_ctrl.suppress()
        try:
            m = whisper.load_model(model_name, device=whisper_device)
        finally:
            stderr_ctrl.restore()
        return "whisper", m


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def compute_wer(reference, hypothesis):
    from jiwer import wer

    ref_clean = normalize_text(reference)
    hyp_clean = normalize_text(hypothesis)
    if not ref_clean and not hyp_clean:
        return 0.0
    return wer(ref_clean, hyp_clean)


def run_benchmark(audio_dir, tsv_path, model_names, language=None, device=None):
    transcripts = load_transcripts(tsv_path)
    wav_files = sorted(f for f in os.listdir(audio_dir) if f.endswith(".wav"))
    matched = [f for f in wav_files if f in transcripts]

    if not matched:
        print("No matching audio/transcript pairs found.")
        return None, None

    loaded = {}
    for name in model_names:
        backend, model = load_model(name, device=device)
        loaded[name] = (backend, model)

    results = []
    total = len(matched) * len(loaded)

    bar = tqdm.tqdm(total=total, desc="Transcribing")
    for wav_file in matched:
        wav_path = os.path.join(audio_dir, wav_file)
        reference = transcripts[wav_file]
        duration = get_audio_duration(wav_path)

        for name, (backend, model) in loaded.items():
            start = time.perf_counter()
            if backend == "whisper":
                hypothesis = transcribe_whisper(model, wav_path, language=language)
            else:
                hypothesis = transcribe_hf(model, wav_path)
            elapsed = time.perf_counter() - start

            wer_score = compute_wer(reference, hypothesis)
            rtf = elapsed / duration if duration > 0 else float("nan")

            results.append(
                {
                    "model": display_name(name),
                    "file": wav_file,
                    "wer": wer_score,
                    "rtf": rtf,
                    "latency_s": round(elapsed, 3),
                    "duration_s": round(duration, 3),
                    "reference": reference,
                    "hypothesis": hypothesis,
                }
            )
            bar.update(1)
    bar.close()

    df = pd.DataFrame(results)
    summary = (
        df.groupby("model")
        .agg(
            mean_wer=("wer", "mean"),
            std_wer=("wer", "std"),
            mean_rtf=("rtf", "mean"),
            std_rtf=("rtf", "std"),
            mean_latency=("latency_s", "mean"),
            files=("file", "count"),
        )
        .round(4)
    )

    print("\n" + "=" * 70)
    print("  PER-FILE RESULTS")
    print("=" * 70)
    pivot = df.pivot_table(index="file", columns="model", values="wer", aggfunc="mean")
    col_widths = {col: max(len(col), *[len(str(r)) for r in pivot[col]] + [2]) + 2 for col in pivot.columns}
    header = f"  {'File':<16}"
    for col in pivot.columns:
        short = col.split("/")[-1] if "/" in col else col
        header += f" {short:^{col_widths[col]}}"
    print(header)
    sep = "  " + "-" * 14 + "+" + "+".join("-" * col_widths[c] for c in pivot.columns)
    print(sep)
    for fname, row in pivot.iterrows():
        line = f"  {fname:<16}"
        for col in pivot.columns:
            line += f" {row[col]:^{col_widths[col]-2}.4f}"
        print(line)

    print("\n" + "=" * 70)
    print("  AGGREGATE RESULTS")
    print("=" * 70)
    for row in summary.itertuples():
        print(f"\n  Model: {row.Index}")
        print(f"    WER (mean+/-std): {row.mean_wer:.4f} +/- {row.std_wer:.4f}")
        print(f"    RTF(mean+/-std):  {row.mean_rtf:.4f} +/- {row.std_rtf:.4f}")
        print(f"    Avg latency:      {row.mean_latency:.2f}s")
        print(f"    Files:            {row.files}")

    return df, summary


def main():
    parser = argparse.ArgumentParser(
        description="Simple ASR benchmark for speech corpora.",
    )
    parser.add_argument(
        "audio_dir",
        help="Directory with .wav files and line_index_asr.tsv",
    )
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=["tiny", "whisper-small-yoruba"],
        help=(
            "Models to compare. Standard Whisper sizes (tiny, small, etc.), "
            "alias 'yoruba', or HuggingFace IDs. Default: tiny yoruba"
        ),
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help='Language code for standard Whisper models (e.g. "yo"). Ignored for HF models.',
    )
    parser.add_argument(
        "-d",
        "--device",
        default=detect_device(),
        help="Device: 'mps' (Mac), 'cuda' (NVIDIA GPU), or 'cpu'. Default: auto-detected.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Save detailed per-file results to CSV.",
    )
    args = parser.parse_args()

    tsv_path = os.path.join(args.audio_dir, "line_index_asr.tsv")
    if not os.path.exists(tsv_path):
        print(f"Transcript file not found: {tsv_path}")
        return

    df, summary = run_benchmark(
        args.audio_dir,
        tsv_path,
        args.models,
        language=args.language,
        device=args.device,
    )

    if args.output and df is not None:
        df.to_csv(args.output, index=False, encoding="utf-8")
        print(f"\nDetailed results saved to {args.output}")


if __name__ == "__main__":
    main()
