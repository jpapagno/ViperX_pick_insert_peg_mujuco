"""Generate a designed Qwen voice locally and render the full submission."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from build_submission_video import OUT, ROOT, ffmpeg, stamp


STYLE = (
    "An adult American English narrator with a clear, natural mid-register voice. "
    "Speak as an engineer explaining a lab result to another engineer. "
    "Direct, matter-of-fact, composed and conversational. Give every word clear consonants, "
    "especially numbers and technical terms. Use a steady, moderately brisk pace and brief "
    "pauses at sentence boundaries. Close-miked, clean and dry. No announcer delivery, dramatic "
    "emphasis, vocal fry, whispering, filler, or added words."
)
REFERENCE = (
    "I built a robot simulation to study precision insertion. The arm reaches the target, "
    "then makes small corrections as the peg meets the fixture. Here is what I measured."
)


def open_model(path):
    return Qwen3TTSModel.from_pretrained(
        str(path), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True
    )


def trim(wave, rate):
    samples = np.flatnonzero(np.abs(wave) > 0.008)
    if not samples.size:
        raise ValueError("Qwen returned silent audio.")
    return wave[max(0, samples[0] - rate // 20):samples[-1] + rate // 15]


def script_cues():
    board = json.loads((OUT / "storyboard.json").read_text(encoding="utf-8"))
    elapsed = 0
    cues = []
    for section in board["scenes"]:
        for shot in section["shots"]:
            if line := shot["narration"]:
                caption = line.format_map(board["metrics"])
                spoken = caption.replace("MuJoCo", "Moo Jo Co")
                spoken = spoken.replace("%", " percent")
                cues.append((elapsed + 0.24, shot["duration"] - 0.54, caption, spoken))
            elapsed += shot["duration"]
    return cues


def synthesize(model_dir, cues, work):
    design = open_model(model_dir / "VoiceDesign")
    waves, rate = design.generate_voice_design(
        text=REFERENCE, language="English", instruct=STYLE, max_new_tokens=260
    )
    reference = trim(waves[0], rate)
    sf.write(work / "voice_reference.wav", reference, rate)
    del design
    gc.collect()
    torch.cuda.empty_cache()
    print("Voice design complete. Loading the local Base voice model.", flush=True)
    base = open_model(model_dir / "Base")
    prompt = base.create_voice_clone_prompt(ref_audio=(reference, rate), ref_text=REFERENCE)
    tracks = []
    for index, (start, available, caption, spoken) in enumerate(cues):
        waves, sample_rate = base.generate_voice_clone(
            text=spoken, language="English", voice_clone_prompt=prompt,
            max_new_tokens=240, temperature=0.72, top_p=0.9
        )
        wave = trim(waves[0], sample_rate)
        source = work / f"line-{index:02}.wav"
        sf.write(source, wave, sample_rate)
        duration = len(wave) / sample_rate
        tempo = max(1, duration / available)
        tracks.append((source, start, duration / tempo, tempo, caption))
        print(f"Line {index + 1}/{len(cues)} | {duration:.2f} s | pace {tempo:.2f}x",
              flush=True)
    return tracks


def mix(tracks, work):
    args = []
    filters = []
    blocks = []
    for i, (source, start, length, tempo, caption) in enumerate(tracks):
        args += ["-i", source]
        filters.append(
            f"[{i}:a]atempo={tempo:.8f},aresample=48000,"
            f"adelay={round(start * 1000)}:all=1[a{i}]"
        )
        wrapped = textwrap.wrap(caption, width=43)
        groups = ["\n".join(wrapped[k:k + 2]) for k in range(0, len(wrapped), 2)]
        weight = sum(len(group) for group in groups)
        cursor = start
        for group in groups:
            end = cursor + length * len(group) / weight
            blocks.append(f"{len(blocks) + 1}\n{stamp(cursor)} --> {stamp(end)}\n{group}\n")
            cursor = end
    labels = "".join(f"[a{i}]" for i in range(len(tracks)))
    filters.append(f"{labels}amix=inputs={len(tracks)}:normalize=0[voice]")
    wav = work / "qwen_narration.wav"
    srt = work / "qwen_subtitles.srt"
    ffmpeg(*args, "-filter_complex", ";".join(filters), "-map", "[voice]", wav)
    srt.write_text("\n".join(blocks), encoding="utf-8")
    return wav, srt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True,
                        help="directory containing local VoiceDesign and Base models")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/ViperX_Submission.mp4")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.manual_seed(1933)
    print("Designing a direct technical narration using local Qwen weights.", flush=True)
    tracks = synthesize(args.models, script_cues(), args.work)
    wav, srt = mix(tracks, args.work)
    temporary_video = args.work / "verified-submission.mp4"
    subprocess.run([sys.executable, ROOT / "scripts/build_submission_video.py",
                    "--voice", wav, "--captions", srt, "--output", temporary_video],
                   cwd=ROOT, check=True)
    os.replace(temporary_video, args.output)
    print(f"Finished: {args.output}", flush=True)


if __name__ == "__main__":
    main()
