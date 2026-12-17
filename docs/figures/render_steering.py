"""Regenerate scwm-steering.png from the local RoR2 development pair (NumPy, Pillow)."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "examples/ror2/train_fork_1212/live11/pair.npz"
FORK, END = 40, 72
INK, MUTED, LEFT, RIGHT = "#162c42", "#455d73", "#006b5b", "#4146a5"


def font(size, bold):
    for family in (
        ("Arial Bold.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("Arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(family, 2 * size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans to render the steering diagram")


def main():
    with np.load(PAIR) as data:
        look = data["look"][:, FORK : END + 1].astype(np.float64)
        pixels = data["pixels"]
        shots = [pixels[i, frame] for i, frame in ((0, END), (0, FORK), (1, END))]
        expected = np.zeros((2, END - FORK))
        expected[:, :8] = [[-9], [9]]
        np.testing.assert_allclose(data["yaw"][:, FORK:END], expected)
        np.testing.assert_array_equal(data["w"][:, FORK:END], np.ones_like(expected))
    heading = np.unwrap(np.arctan2(look[..., 0], look[..., 2]), axis=1)
    turn = np.degrees(heading - heading[:, :1])
    np.testing.assert_allclose(turn[:, -1], [-72, 72], atol=0.1)

    image = Image.new("RGB", (1920, 1330), "white")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size=18, color=MUTED, bold=False, anchor="lm"):
        draw.text(
            (2 * x, 2 * y), label, font=font(size, bold), fill=color, anchor=anchor
        )

    def line(points, color, width=1):
        draw.line(
            [(round(2 * x), round(2 * y)) for x, y in points],
            fill=color,
            width=2 * width,
        )

    text(32, 35, "RoR2 steering: one start, two real outcomes", 32, INK, True)
    text(
        33,
        75,
        "Game recordings, not predictions   /   Both runs hold forward. Only eight yaw commands differ.",
    )
    for x, shot, label, color in zip(
        [30, 336, 642],
        shots,
        ["Left  /  frame 72", "Shared prompt  /  frame 40", "Right  /  frame 72"],
        [LEFT, INK, RIGHT],
        strict=True,
    ):
        tile = (
            Image.fromarray(shot)
            .convert("RGB")
            .resize((576, 324), Image.Resampling.LANCZOS)
        )
        image.paste(tile, (2 * x, 202))
        text(x + 144, 287, label, 20, color, True, "mm")

    text(32, 336, "Measured heading change (degrees)", 21, INK, True)

    def x_at(frame):
        return 88 + 24 * (frame - FORK)

    def y_at(angle):
        return 478 - 1.25 * angle

    draw.rectangle((176, 752, 560, 1160), fill="#edf2f7")
    text(184, 362, "±9° per tick", 17, INK, True, "mm")
    text(568, 362, "Zero yaw for 24 ticks", 17, INK, True, "mm")
    for angle in (-72, 0, 72):
        y = y_at(angle)
        line([(88, y), (856, y)], "#bdcbd5")
        text(73, y, f"{angle}°", anchor="rm")
    for frame in (40, 44, 48, 56, 64, 72):
        x = x_at(frame)
        line([(x, 580), (x, 587)], MUTED)
        text(x, 603, str(frame), anchor="mm")
    for row, color in zip(turn, [LEFT, RIGHT], strict=True):
        line([(x_at(i), y_at(a)) for i, a in enumerate(row, FORK)], color, 4)
        text(870, y_at(row[-1]), f"{row[-1]:+.0f}°", 20, color, True)
    text(32, 640, "Source: live11/pair.npz  ·  golemplains2, seed 11", 16)
    text(928, 640, "Observation frame", 17, INK, True, "rm")
    image.resize((1440, 998), Image.Resampling.LANCZOS).save(
        Path(__file__).with_name("scwm-steering.png")
    )


if __name__ == "__main__":
    main()
