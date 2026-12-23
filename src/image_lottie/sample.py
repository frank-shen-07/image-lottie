"""Generate a landscape and a matching disparity map (white is nearest)."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 960, 540


def noise(rng, scale, amp):
    small = rng.random((H // scale + 2, W // scale + 2))
    big = Image.fromarray((small * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return (np.asarray(big, dtype=np.float32) / 255.0 - 0.5) * amp


def ridge(y0, amp, freq, phase):
    x = np.arange(W)
    return y0 + amp * (np.sin(x * freq + phase) * 0.6 + np.sin(x * freq * 2.3 + phase * 1.7) * 0.4)


def main(outdir):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    disp = np.zeros((H, W), np.float32)
    # Sky and sun
    t = yy / H
    rgb[:] = np.stack([0.55 + 0.4 * t, 0.70 + 0.2 * t, 0.95 - 0.05 * t], -1)
    sun = (xx - 690) ** 2 + (yy - 150) ** 2 < 48**2
    rgb[sun] = (1.0, 0.92, 0.6)
    disp[:] = 0.02
    # Far mountains
    m = yy > ridge(250, 55, 0.009, 1.0)[None, :]
    rgb[m] = np.stack(
        [0.42 + noise(rng, 9, 0.06), 0.47 + noise(rng, 9, 0.06), 0.62 + noise(rng, 9, 0.06)], -1
    )[m]
    disp[m] = 0.18 + 0.04 * (yy[m] - 200) / 300
    # Rolling hills
    hills = yy > ridge(330, 30, 0.006, 2.5)[None, :]
    tex = noise(rng, 5, 0.10)
    rgb[hills] = np.stack([0.35 + tex, 0.60 + tex, 0.30 + tex * 0.5], -1)[hills]
    disp[hills] = 0.40 + 0.12 * (yy[hills] - 300) / 240
    # The house and tree share a depth
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    dimg = Image.fromarray((disp * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    dd = ImageDraw.Draw(dimg)
    sub = int(0.68 * 255)
    house = [(380, 300), (520, 300), (520, 410), (380, 410)]
    roof = [(365, 305), (450, 235), (535, 305)]
    d.polygon(house, fill=(230, 214, 186))
    dd.polygon(house, fill=sub)
    d.polygon(roof, fill=(178, 60, 52))
    dd.polygon(roof, fill=sub)
    d.rectangle([435, 350, 465, 410], fill=(110, 70, 45))
    d.rectangle([395, 325, 425, 350], fill=(120, 170, 210))
    d.rectangle([477, 325, 507, 350], fill=(120, 170, 210))
    d.rectangle([566, 330, 580, 412], fill=(100, 66, 40))
    dd.rectangle([566, 330, 580, 412], fill=sub)
    d.ellipse([530, 250, 616, 345], fill=(52, 120, 58))
    dd.ellipse([530, 250, 616, 345], fill=sub)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    disp = np.asarray(dimg, dtype=np.float32) / 255.0
    # Foreground meadow and rocks
    fg = yy > ridge(445, 18, 0.011, 0.3)[None, :]
    tex = noise(rng, 3, 0.16)
    rgb[fg] = np.stack([0.30 + tex, 0.50 + tex, 0.18 + tex * 0.5], -1)[fg]
    disp[fg] = 0.85 + 0.15 * (yy[fg] - 430) / 110
    for cx, cy, r in [(140, 470, 46), (820, 480, 38), (250, 500, 26)]:
        rock = ((xx - cx) / 1.4) ** 2 + (yy - cy) ** 2 < r**2
        shade = 0.45 + 0.25 * (cy - yy) / r + noise(rng, 2, 0.08)
        rgb[rock] = np.stack([shade, shade, shade * 1.05], -1)[rock]
        disp[rock] = 0.92
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(out / "sample.png")
    Image.fromarray((np.clip(disp, 0, 1) * 255).astype(np.uint8)).save(out / "sample_disparity.png")
    print("wrote", out / "sample.png", "and", out / "sample_disparity.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample")
