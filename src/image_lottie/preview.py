"""Previews: a looping GIF from rendered frames (Pillow only), and MP4, GIF and a
four-frame contact sheet from a folder of PNG frames (needs FFmpeg with libx264)."""

import subprocess
from pathlib import Path

from PIL import Image


def save_gif(path, frames, fps):
    """Save frames as a looping GIF. GIF stores delays in centiseconds, so spread the rounding."""
    times = [round(n * 100 / fps) for n in range(len(frames) + 1)]
    durations = [10 * (y - x) for x, y in zip(times, times[1:])]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return Path(path)


def write_previews(directory, output, stem, doc, gif_width):
    directory, output = Path(directory), Path(output)
    movie = output / f"{stem}.mp4"
    gif = output / f"{stem}.gif"
    sheet = output / f"{stem}_frames.png"
    fps, w, h = doc["fr"], doc["w"], doc["h"]
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(directory / "%04d.png"),
            "-vf",
            "scale=max(2\\,trunc(iw/2)*2):max(2\\,trunc(ih/2)*2)",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-crf",
            "20",
            str(movie),
        ],
        check=True,
    )

    def frames():
        for f in range(doc["op"]):
            with Image.open(directory / f"{f:04d}.png") as image:
                yield image.resize((gif_width, max(1, round(h * gif_width / w))), Image.LANCZOS)

    small = frames()
    next(small).save(
        gif, save_all=True, append_images=small, duration=round(1000 / fps), loop=0, optimize=True
    )
    strip = Image.new("RGB", (2 * w, 2 * h))
    for i in range(4):
        with Image.open(directory / f"{i * doc['op'] // 4:04d}.png") as image:
            strip.paste(image, ((i % 2) * w, (i // 2) * h))
    strip.save(sheet)
    return movie, gif, sheet
