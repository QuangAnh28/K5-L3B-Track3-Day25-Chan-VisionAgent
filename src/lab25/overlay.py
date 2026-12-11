"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = box
    return [
        round(xmin * img_w / 1000),
        round(ymin * img_h / 1000),
        round(xmax * img_w / 1000),
        round(ymax * img_h / 1000),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size
    stroke = max(3, round(min(width, height) / 160))

    for box, label, color, line_width in (
        (gold_box, "GOLD", GOLD_COLOR, 2 * stroke),
        (pred_box, "PRED", PRED_COLOR, stroke),
    ):
        if box is None:
            continue

        x1, y1, x2, y2 = norm1000_to_pixels(box, width, height)
        x2, y2 = min(x2, width - 1), min(y2, height - 1)
        x1, y1 = min(x1, x2), min(y1, y2)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        _, _, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
        label_x = max(0, min(x1, width - text_right - 1))
        label_y = y1 - text_bottom - 2 if label == "GOLD" else y2 + 2
        label_y = max(0, min(label_y, height - text_bottom - 1))
        draw.text((label_x, label_y), label, fill=color, font=font)

    if caption:
        bounds = draw.textbbox((6, 6), caption, font=font)
        draw.rectangle((0, 0, bounds[2] + 6, bounds[3] + 6), fill="black")
        draw.text((6, 6), caption, fill="white", font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path
