"""Compose the submission from archived media. Run with --help for options."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "videos/submission"
WIDTH, HEIGHT, FPS = 1920, 1080, 30
BG = "#0c1525"
PANEL = "#121f32"
INK = {"white": "#f4f7ff", "muted": "#b8c8df", "blue": "#9bbef5",
       "green": "#8de2b2", "amber": "#ffcb85"}
FONT_DIR = Path(os.environ.get("WINDIR", "/usr/share/fonts/truetype/dejavu")) / (
    "Fonts" if os.name == "nt" else ""
)


def ffmpeg_binary():
    if binary := os.environ.get("SUBMISSION_FFMPEG") or shutil.which("ffmpeg"):
        return binary
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg(*args, log="error", check=True):
    result = subprocess.run(
        [ffmpeg_binary(), "-hide_banner", "-nostdin", "-loglevel", log,
         "-y", *map(str, args)], capture_output=True
    )
    if check and result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return result


def media_info(path):
    return ffmpeg("-i", path, log="info", check=False).stderr.decode(
        "utf-8", errors="replace"
    )


def media_duration(info):
    hours, minutes, seconds = re.search(
        r"Duration: (\d+):(\d+):(\d+\.\d+)", info
    ).groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def draw_text(draw, x, y, size, tone, content, bold=False, width=None):
    names = ("segoeuib.ttf", "segoeui.ttf") if os.name == "nt" else (
        "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"
    )
    font = ImageFont.truetype(str(FONT_DIR / names[0 if bold else 1]), size)
    if width is not None:
        lines = []
        for paragraph in content.split("\n"):
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}".strip()
                if line and draw.textlength(candidate, font=font) > width:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        content = "\n".join(lines)
    box = draw.multiline_textbbox((x, y), content, font=font, spacing=12)
    if box[2] > WIDTH - 52 or box[3] > HEIGHT - 19:
        raise ValueError(f"Text outside safe area {box}: {content}")
    draw.multiline_text((x, y), content, font=font, fill=INK[tone], spacing=12)


def canvas(shot, chapter, metrics, path):
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle((65, 61, 105, 67), fill=INK["blue"])
    draw_text(draw, 122, 47, 25, "blue", chapter.upper(), True)
    draw_text(draw, 65, 94, shot.get("title_size", 68), "white", shot["title"], True)
    draw.line((65, 200, 1855, 200), fill="#314460", width=2)
    if shot.get("subhead"):
        draw_text(draw, 65, 219, 29, "muted", shot["subhead"].format_map(metrics))
    for asset in shot.get("media", []):
        x, y, w, h = asset["rect"]
        draw.rectangle((x - 1, y - 1, x + w, y + h), fill="#314460")
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=PANEL)
        if "start" not in asset:
            with Image.open(ROOT / asset["source"]) as original:
                figure = original.convert("RGBA")
                figure.thumbnail((w, h), Image.Resampling.LANCZOS)
                if asset.get("enlarge"):
                    ratio = min(w / figure.width, h / figure.height)
                    figure = figure.resize((round(figure.width * ratio),
                                            round(figure.height * ratio)),
                                           Image.Resampling.LANCZOS)
                img.paste(figure, (x + (w - figure.width) // 2,
                                   y + (h - figure.height) // 2), figure)
        if asset.get("label"):
            draw_text(draw, x, y + h + 8, 26, "muted", asset["label"], True, w)
    for x, y, size, tone, content, bold, width in shot.get("text", []):
        draw_text(draw, x, y, size, tone, content.format_map(metrics), bold, width)
    for x, y, w, h, proportion, colour in shot.get("bars", []):
        draw.rectangle((x, y, x + w, y + h), fill="#26374e")
        value = float(str(proportion).format_map(metrics))
        if value:
            draw.rectangle((x, y, x + round(w * value), y + h), fill=INK[colour])
    draw.line((65, 1022, 1855, 1022), fill="#314460", width=2)
    draw_text(draw, 65, 1032, 20, "muted", "VIPERX 300S  /  MUJOCO")
    img.save(path)


def render_shot(shot, chapter, metrics, scratch, number, preview):
    plate = scratch / f"plate-{number:02}.png"
    canvas(shot, chapter, metrics, plate)
    duration = shot["duration"]
    args = ["-loop", 1, "-framerate", FPS, "-i", plate]
    graph = ["[0:v]format=yuv420p[v0]"]
    videos = [asset for asset in shot.get("media", []) if "start" in asset]
    for idx, asset in enumerate(videos, 1):
        x, y, w, h = asset["rect"]
        source_length = asset["end"] - asset["start"]
        rate = duration / source_length
        args += ["-threads", 1, "-ss", asset["start"], "-t", source_length,
                 "-i", ROOT / asset["source"]]
        crop = f"crop={asset['crop']}," if "crop" in asset else ""
        graph.append(
            f"[{idx}:v]{crop}setpts={rate:.9f}*(PTS-STARTPTS),fps={FPS},"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x121f32[c{idx}]"
        )
        graph.append(f"[v{idx - 1}][c{idx}]overlay={x}:{y}:repeatlast=1[v{idx}]")
    transition = "fade=t=in:d=0.18," if shot.get("transition") == "fade" else ""
    scale = "scale=640:360," if preview else ""
    graph.append(f"[v{len(videos)}]{transition}{scale}format=yuv420p[out]")
    if preview:
        output = scratch / f"preview-{number:02}.png"
        args_out = ["-ss", duration / 2, "-frames:v", 1, "-update", 1]
    else:
        output = scratch / f"shot-{number:02}.mp4"
        args_out = ["-frames:v", round(duration * FPS), "-c:v", "libx264",
                    "-threads", 4, "-preset", "veryfast", "-crf", 19]
    ffmpeg(*args, "-filter_complex_threads", 2, "-filter_complex",
           ";".join(graph), "-map", "[out]", "-an", *args_out, output)
    return output


def synthesize(lines, scratch):
    payload = scratch / "speech.json"
    payload.write_text(json.dumps(lines, ensure_ascii=True), encoding="ascii")
    script = scratch / "speak.ps1"
    script.write_text(
        """param($json, $dir)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoice('Microsoft David Desktop')
$voice.Rate = 0
$lines = Get-Content -Raw -LiteralPath $json | ConvertFrom-Json
for ($i = 0; $i -lt $lines.Count; $i++) {
    $voice.SetOutputToWaveFile((Join-Path $dir "speech-$i.wav"))
    $voice.Speak($lines[$i])
    $voice.SetOutputToNull()
}
$voice.Dispose()
""", encoding="utf-8"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", script, payload, scratch], check=True)


def stamp(seconds):
    millis = round(seconds * 1000)
    whole, fraction = divmod(millis, 1000)
    minutes, sec = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{sec:02},{fraction:03}"


def narration(shots, duration, scratch, replacement):
    lines = [shot["narration"] for shot in shots if shot["narration"]]
    if not replacement:
        synthesize(lines, scratch)
    script, subtitles = [], []
    speech_idx = 0
    offset = 0
    inputs, filters = [], []
    speech_end = 0
    for shot in shots:
        if line := shot["narration"]:
            start = offset + 0.26
            available = shot["duration"] - 0.57
            if replacement:
                length = available
            else:
                wav = scratch / f"speech-{speech_idx}.wav"
                spoken = media_duration(media_info(wav))
                tempo = max(1.0, spoken / available)
                length = spoken / tempo
                inputs += ["-i", wav]
                filters.append(
                    f"[{speech_idx}:a]atempo={tempo:.6f},"
                    f"aresample=48000,adelay={round(start * 1000)}:all=1[a{speech_idx}]"
                )
            speech_end = start + length
            script.append(f"{stamp(start)[:8]}  {line}")
            # Bound reading length while following each phrase's actual speech window.
            chunks = textwrap.wrap(line, width=41, break_long_words=False)
            groups = ["\n".join(chunks[pos:pos + 2]) for pos in range(0, len(chunks), 2)]
            weight = sum(len(group) for group in groups)
            cursor = start
            for group in groups:
                end = cursor + length * len(group) / weight
                subtitles.append(
                    f"{len(subtitles) + 1}\n{stamp(cursor)} --> {stamp(end)}\n{group}\n"
                )
                cursor = end
            speech_idx += 1
        offset += shot["duration"]
    (OUT / "narration.txt").write_text("\n\n".join(script) + "\n", encoding="utf-8")
    captions = OUT / "subtitles.srt"
    if not replacement or not captions.exists():
        captions.write_text("\n".join(subtitles), encoding="utf-8")
    output = scratch / "voice.m4a"
    if replacement:
        speech_end = media_duration(media_info(replacement))
        if speech_end > duration - 0.3:
            raise ValueError("Leave at least 0.3 seconds after the last narration audio.")
        ffmpeg("-i", replacement, "-af", "volume=-3dB,apad", "-t", duration,
               "-ac", 1, "-ar", 48000, "-c:a", "aac", "-b:a", "128k", output)
    else:
        mix = "".join(f"[a{i}]" for i in range(speech_idx))
        filters.append(f"{mix}amix=inputs={speech_idx}:normalize=0,"
                       "volume=-3dB,alimiter=limit=0.75:level=0:latency=1,apad[voice]")
        ffmpeg(*inputs, "-filter_complex", ";".join(filters), "-map", "[voice]",
               "-t", duration, "-ac", 1, "-ar", 48000, "-c:a", "aac",
               "-b:a", "128k", output)
    return output, speech_end


def contact_sheet(frames, shots, output):
    tile_w, tile_h = 544, 306
    sheet = Image.new("RGB", (3 * (tile_w + 18) + 18,
                             ((len(frames) + 2) // 3) * (tile_h + 32) + 18), BG)
    draw = ImageDraw.Draw(sheet)
    offset = 0
    for index, (frame, shot) in enumerate(zip(frames, shots, strict=True)):
        row, col = divmod(index, 3)
        x, y = 18 + col * (tile_w + 18), 12 + row * (tile_h + 32)
        with Image.open(frame) as im:
            sheet.paste(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x, y + tile_h + 5), f"{stamp(offset)[:8]}   {shot['title']}",
                  fill=INK["muted"], font=ImageFont.truetype("arial.ttf", 17)
                  if os.name == "nt" else ImageFont.load_default())
        offset += shot["duration"]
    sheet.save(output, quality=90)


def verify(path, duration, audio):
    info = media_info(path)
    actual = media_duration(info)
    if not (115 <= actual <= 120 and abs(actual - duration) < 0.04):
        raise ValueError(f"Unexpected duration: {actual}")
    if not re.search(r"Video: h264[^\n]+1920x1080[^\n]+30 fps", info):
        raise ValueError(info)
    if audio != bool(re.search(r"Audio: aac", info)):
        raise ValueError(info)
    if audio:
        scan = ffmpeg("-i", path, "-vn", "-af", "volumedetect", "-f", "null",
                      os.devnull, log="info").stderr.decode("utf-8", errors="replace")
        peak = float(re.search(r"max_volume: (-?[\d.]+) dB", scan).group(1))
        if not -25 < peak <= -0.5:
            raise ValueError(f"Narration peak outside expected range: {peak} dBFS")
        print(f"Narration sample peak: {peak:.1f} dBFS")
    print(f"{path.name}: {actual:.2f} s, {path.stat().st_size:,} bytes")


def mux(silent, voice, output, captions):
    ffmpeg("-i", silent, "-i", voice, "-i", captions, "-map", "0:v:0", "-map",
           "1:a:0", "-map", "2:s:0", "-c:v", "copy", "-c:a", "copy", "-c:s",
           "mov_text", "-metadata:s:s:0", "language=eng", "-disposition:s:0",
           "0", "-movflags", "+faststart", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="only render a preview sheet")
    parser.add_argument("--voice", type=Path, help="mix a timestamp-aligned WAV or other audio")
    parser.add_argument("--voice-only", action="store_true", help="reuse the rendered silent MP4")
    parser.add_argument("--captions", type=Path, help="use a retimed SRT with replacement audio")
    parser.add_argument("--output", type=Path, default=OUT / "submission.mp4",
                        help="path to the final narrated MP4")
    args = parser.parse_args()
    if args.voice_only and (not args.voice or args.preview):
        parser.error("--voice-only requires --voice and a previously rendered silent MP4")
    board = json.loads((OUT / "storyboard.json").read_text(encoding="utf-8"))
    metrics = board["metrics"]
    shots = []
    playback = []
    for scene in board["scenes"]:
        for shot in scene["shots"]:
            shot["narration"] = shot.get("narration", "").format_map(metrics)
            shots.append(shot)
            playback.append(scene["section"])
    duration = sum(s["duration"] for s in shots)
    if not 115 <= duration <= 118:
        raise ValueError("Storyboard duration must fall between 115 and 118 seconds.")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="viper-submission-") as work:
        scratch = Path(work)
        silent = OUT / "submission_no_narration.mp4"
        if not args.voice_only:
            segments = []
            for i, (shot, chapter) in enumerate(zip(shots, playback, strict=True)):
                print(f"{i + 1}/{len(shots)} {shot['title']}", flush=True)
                segments.append(render_shot(shot, chapter, metrics, scratch, i, args.preview))
            if args.preview:
                contact_sheet(segments, shots, OUT / "preview.jpg")
                return
            concat = scratch / "concat.txt"
            concat.write_text("".join(f"file '{p.name}'\n" for p in segments), encoding="ascii")
            ffmpeg("-f", "concat", "-safe", 0, "-i", concat, "-map", "0:v:0",
                   "-c", "copy", "-movflags", "+faststart", silent)
            frames = []
            offset = 0
            for i, shot in enumerate(shots):
                frame = scratch / f"frame-{i:02}.png"
                ffmpeg("-ss", offset + shot["duration"] / 2, "-i", silent,
                       "-frames:v", 1, "-vf", "scale=960:540", "-update", 1, frame)
                frames.append(frame)
                offset += shot["duration"]
            contact_sheet(frames, shots, OUT / "contact_sheet.jpg")
        verify(silent, duration, False)
        voice, speech_end = narration(shots, duration, scratch, args.voice)
        narrated = args.output
        mux(silent, voice, narrated, args.captions or OUT / "subtitles.srt")
        verify(narrated, duration, True)
        print(f"Narration end: {speech_end:.2f} s")


if __name__ == "__main__":
    main()
