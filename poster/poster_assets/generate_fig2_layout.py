#!/usr/bin/env python3
"""Generate Fig 2: PP-DocLayout_plus-L detection visualization for pages 4 & 5.

Run with the Paddle virtual environment to avoid CUDA conflicts with PyTorch:
    ./venv_paddle/bin/python poster_assets/generate_fig2_layout.py

Outputs (saved in poster_assets/):
    - fig2_layout_page4.png
    - fig2_layout_page5.png
    - fig2_layout_pages_4_5.png   (side-by-side poster-ready composite, 300 DPI)
"""

import os
import sys
import argparse

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.converter.gpu_config import setup_paddle_gpu_environment
setup_paddle_gpu_environment()

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paddleocr import LayoutDetection


# Clean academic color palette (RGB) for layout bounding boxes
LABEL_COLORS = {
    "image": (37, 99, 235),            # Blue
    "chart": (37, 99, 235),            # Blue
    "figure_title": (234, 88, 12),     # Orange
    "table": (124, 58, 237),           # Purple
    "table_title": (147, 51, 234),     # Purple
    "text": (22, 163, 74),             # Green
    "paragraph": (22, 163, 74),        # Green
    "paragraph_title": (13, 148, 136), # Teal
    "doc_title": (13, 148, 136),       # Teal
    "header": (100, 116, 139),         # Slate
    "footer": (100, 116, 139),         # Slate
    "number": (100, 116, 139),         # Slate
}
DEFAULT_COLOR = (71, 85, 105)


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_boxes_pil(rgb_img: np.ndarray, boxes: list, page_label: str) -> Image.Image:
    """Draws clean high-contrast academic bounding boxes and tags on a page image."""
    base = Image.fromarray(rgb_img).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    draw_tx = ImageDraw.Draw(base)

    h, w = rgb_img.shape[:2]
    stroke = max(4, int(min(w, h) * 0.0028))
    font_size = max(20, int(min(w, h) * 0.014))
    font = load_font(font_size)

    # Draw image/title/text boxes clearly (skip tiny header/number noise labels for readability)
    for box in boxes:
        label = str(box.get("label", "unknown"))
        score = float(box.get("score", 0.0))
        x1, y1, x2, y2 = [float(v) for v in box["coordinate"]]
        color = LABEL_COLORS.get(label, DEFAULT_COLOR)

        # Semi-transparent fill tint
        draw_ov.rectangle([x1, y1, x2, y2], fill=(*color, 26), outline=(*color, 235), width=stroke)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)

    # Draw crisp pill tags on top layer
    for box in boxes:
        label = str(box.get("label", "unknown"))
        if label in {"number", "header", "footer"}:
            continue
        score = float(box.get("score", 0.0))
        x1, y1, x2, y2 = [float(v) for v in box["coordinate"]]
        color = LABEL_COLORS.get(label, DEFAULT_COLOR)
        tag = f"{label} ({score:.2f})"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 8, 4
        ty = max(0, y1 - th - pad_y * 2)
        draw.rectangle([x1, ty, x1 + tw + pad_x * 2, ty + th + pad_y * 2], fill=color)
        draw.text((x1 + pad_x, ty + pad_y), tag, fill=(255, 255, 255), font=font)

    # Subtle page border + bottom label strip
    border_w = 4
    draw.rectangle([0, 0, w - 1, h - 1], outline=(148, 163, 184), width=border_w)
    return composed


def make_composite(img_left: Image.Image, img_right: Image.Image, out_path: str) -> None:
    """Combines pages 4 & 5 side-by-side with clean legend bar at top."""
    target_h = 1800
    def resize_h(im: Image.Image, h: int) -> Image.Image:
        ratio = h / im.height
        return im.resize((int(im.width * ratio), h), Image.Resampling.LANCZOS)

    l_im = resize_h(img_left, target_h)
    r_im = resize_h(img_right, target_h)

    gap = 48
    pad = 40
    top_bar = 100
    canvas_w = pad * 2 + l_im.width + gap + r_im.width
    canvas_h = top_bar + pad + target_h + 70

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(40)
    legend_font = load_font(30)

    # Legend items
    legend = [
        ("image", LABEL_COLORS["image"]),
        ("figure_title", LABEL_COLORS["figure_title"]),
        ("text / paragraph", LABEL_COLORS["text"]),
        ("table", LABEL_COLORS["table"]),
    ]
    lx = pad
    ly = 30
    draw.text((lx, ly), "PP-DocLayout_plus-L:", fill=(15, 23, 42), font=title_font)
    lx += 490
    for name, color in legend:
        draw.rectangle([lx, ly + 8, lx + 34, ly + 38], fill=color)
        draw.text((lx + 46, ly + 6), name, fill=(30, 41, 59), font=legend_font)
        tb = draw.textbbox((0, 0), name, font=legend_font)
        lx += (tb[2] - tb[0]) + 100

    # Paste pages
    y0 = top_bar
    canvas.paste(l_im, (pad, y0))
    canvas.paste(r_im, (pad + l_im.width + gap, y0))

    # Sub-labels (a) and (b)
    draw.text((pad + l_im.width // 2 - 90, y0 + target_h + 14), "(a) Page 4", fill=(0, 0, 0), font=title_font)
    draw.text((pad + l_im.width + gap + r_im.width // 2 - 90, y0 + target_h + 14), "(b) Page 5", fill=(0, 0, 0), font=title_font)

    canvas.save(out_path, dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf",
        default=os.path.join(REPO_ROOT, "test_pdfs", "苗栗區農業專訊第75期(10509).pdf"),
        help="Path to input PDF"
    )
    parser.add_argument("--pages", type=int, nargs="+", default=[4, 5], help="1-based page numbers")
    parser.add_argument("--dpi", type=int, default=200, help="Rendering DPI for visualization")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(REPO_ROOT, "poster_assets"),
        help="Output directory"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.exists(args.pdf):
        raise FileNotFoundError(f"PDF not found: {args.pdf}")

    print(f"[Fig2] Opening PDF: {args.pdf}")
    doc = fitz.open(args.pdf)
    print("[Fig2] Loading PP-DocLayout_plus-L ...")
    model = LayoutDetection(model_name="PP-DocLayout_plus-L")

    rendered_pages = []
    zoom = args.dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for pnum in args.pages:
        idx = pnum - 1
        if idx < 0 or idx >= len(doc):
            raise ValueError(f"Page {pnum} out of range (1..{len(doc)})")
        page = doc[idx]
        pix = page.get_pixmap(matrix=mat, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n).copy()

        tmp_path = os.path.join(args.out_dir, f"_tmp_page{pnum}.png")
        cv2.imwrite(tmp_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        pred = model.predict(tmp_path, batch_size=1, layout_nms=True)
        boxes = pred[0]["boxes"]
        counts = {}
        for b in boxes:
            lbl = b.get("label", "unknown")
            counts[lbl] = counts.get(lbl, 0) + 1
        print(f"[Fig2] Page {pnum}: detected {len(boxes)} boxes -> {counts}")

        annotated = draw_boxes_pil(rgb, boxes, f"Page {pnum}")
        out_single = os.path.join(args.out_dir, f"fig2_layout_page{pnum}.png")
        annotated.save(out_single, dpi=(300, 300))
        print(f"[Fig2] Saved {out_single}")
        rendered_pages.append(annotated)

        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    doc.close()

    if len(rendered_pages) >= 2:
        composite_path = os.path.join(args.out_dir, "fig2_layout_pages_4_5.png")
        make_composite(rendered_pages[0], rendered_pages[1], composite_path)
        print(f"[Fig2] Saved composite {composite_path}")


if __name__ == "__main__":
    main()
