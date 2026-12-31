#!/usr/bin/env python3
"""Generate publication-ready 300 DPI charts & qualitative retrieval figures from benchmark JSON.

Run with the search virtual environment (or any Python with matplotlib, numpy, Pillow):
    ./venv/bin/python poster_assets/generate_charts_and_examples.py

Outputs (saved in poster_assets/):
    - fig5_ablation_overall.png          (5-arm grouped bar chart: Hit@1, Hit@3, Hit@5, MRR@10, nDCG@10)
    - fig6a_per_level_and_l4.png         (L1/L2/L3 Hit@1, L2 Hit@5, and L4 Rejection Accuracy)
    - fig6b_latency_comparison.png       (P50 / Mean / P95 online query latency per arm)
    - fig7a_visual_hit_example.png       (Real L3 visual-description query hit comparison)
    - fig7b_false_positive_suppression.png (Real L4 hard-negative rejected by Full_Pipeline)
"""

import json
import os
import argparse
from typing import Dict, Any, Optional, List
import io

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REPORT = os.path.join(REPO_ROOT, "benchmark", "reports", "report_20261207_two_route.json")
DEFAULT_IMAGE_DATA = os.path.join(REPO_ROOT, "image_data")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "poster_assets")
DEFAULT_API_BASE = os.environ.get("SEARCH_API_BASE", "http://localhost:25643")

ARM_ORDER = ["BM25_Only", "Dense_Only", "RRF_Hybrid", "Vision_Only", "Full_Pipeline"]
ARM_LABELS = ["BM25\nOnly", "Dense\nOnly", "RRF\nHybrid", "Vision\nOnly", "Full\nPipeline"]
ARM_COLORS = {
    "BM25_Only": "#94a3b8",
    "Dense_Only": "#60a5fa",
    "RRF_Hybrid": "#34d399",
    "Vision_Only": "#fbbf24",
    "Full_Pipeline": "#1d4ed8",
}


def setup_matplotlib_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def pick_cjk_font(size: int) -> ImageFont.ImageFont:
    """Loads a Traditional Chinese font if available for qualitative PIL cards."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def pick_bold_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return pick_cjk_font(size)


def load_image_for_id(image_id: str, image_url: str, image_data_dir: str, api_base: str) -> Optional[Image.Image]:
    """Tries local image_data/<uid>/image_datas/<name>.png first, then falls back to local API."""
    if image_id and "_image_" in image_id:
        uid, suffix = image_id.split("_image_", 1)
        for ext in (".png", ".jpg", ".jpeg"):
            local_path = os.path.join(image_data_dir, uid, "image_datas", f"image_{suffix}{ext}")
            if os.path.exists(local_path):
                return Image.open(local_path).convert("RGB")

    if image_url:
        try:
            import requests
            r = requests.get(f"{api_base.rstrip('/')}{image_url}", timeout=10)
            if r.status_code == 200:
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            pass
    return None


def fit_thumb(im: Image.Image, box_w: int, box_h: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), (248, 250, 252))
    canvas.paste(im, ((box_w - im.width) // 2, (box_h - im.height) // 2))
    return canvas


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int, max_lines: int = 2) -> List[str]:
    lines = []
    cur = ""
    for ch in text:
        cand = cur + ch
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = ch
            if len(lines) == max_lines - 1:
                break
    if cur:
        # Ellipsize last line if too long
        while draw.textlength(cur, font=font) > max_w and len(cur) > 3:
            cur = cur[:-2] + "…"
        lines.append(cur)
    return lines[:max_lines]


def plot_fig5_overall(arms: Dict[str, Any], out_path: str):
    metrics = ["Hit@1", "Hit@3", "Hit@5", "MRR@10", "nDCG@10"]
    x = np.arange(len(metrics))
    width = 0.155

    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for i, arm in enumerate(ARM_ORDER):
        vals = [arms[arm]["overall_metrics"][m] for m in metrics]
        offset = (i - 2) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=arm.replace("_", " "),
            color=ARM_COLORS[arm],
            edgecolor="#1e293b" if arm == "Full_Pipeline" else "none",
            linewidth=0.7 if arm == "Full_Pipeline" else 0.0,
        )
        # Annotate Full_Pipeline values cleanly on top
        if arm == "Full_Pipeline":
            for idx_m, (b, v) in enumerate(zip(bars, vals)):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.018,
                    f"{v*100:.1f}%" if "Hit" in metrics[idx_m] else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a"
                )

    ax.set_ylabel("Score", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9, fontweight="bold")
    ax.legend(ncol=5, frameon=True, facecolor="white", edgecolor="#cbd5e1",
              fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[Chart] Saved {out_path}")


def plot_fig6a_per_level(arms: Dict[str, Any], out_path: str):
    categories = ["L1 Exact\nHit@1", "L2 Semantic\nHit@1", "L3 Visual\nHit@1", "L4 Negative\nRejection"]
    x = np.arange(len(categories))
    width = 0.155

    fig, ax = plt.subplots(figsize=(4.4, 3.05))
    for i, arm in enumerate(ARM_ORDER):
        pm = arms[arm]["per_level_metrics"]
        vals = [
            pm["level1_exact_keyword"]["Hit@1"] * 100,
            pm["level2_semantic_qa"]["Hit@1"] * 100,
            pm["level3_visual_description"]["Hit@1"] * 100,
            pm["level4_hard_negative"]["Rejection_Accuracy"] * 100,
        ]
        offset = (i - 2) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=arm.replace("_", " "),
            color=ARM_COLORS[arm],
            edgecolor="#1e293b" if arm == "Full_Pipeline" else "none",
            linewidth=0.6 if arm == "Full_Pipeline" else 0.0,
        )
        if arm == "Full_Pipeline":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 1.8,
                    f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color="#1e3a8a"
                )

    ax.set_ylabel("Accuracy / Rejection (%)", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=7.6, fontweight="bold")
    ax.legend(ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1",
              fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[Chart] Saved {out_path}")


def plot_fig6b_latency(arms: Dict[str, Any], out_path: str):
    x = np.arange(len(ARM_ORDER))
    width = 0.25
    p50_vals = [arms[a]["latency_ms"]["p50"] for a in ARM_ORDER]
    mean_vals = [arms[a]["latency_ms"]["mean"] for a in ARM_ORDER]
    p95_vals = [arms[a]["latency_ms"]["p95"] for a in ARM_ORDER]

    fig, ax = plt.subplots(figsize=(4.4, 3.05))
    b1 = ax.bar(x - width, p50_vals, width, label="P50", color="#93c5fd")
    b2 = ax.bar(x, mean_vals, width, label="Mean", color="#2563eb")
    b3 = ax.bar(x + width, p95_vals, width, label="P95", color="#1e3a8a")

    for b in (b2,):
        for rect in b:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 14, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1e293b")

    ax.set_ylabel("Query Latency (ms)", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, max(p95_vals) * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(ARM_LABELS, fontsize=7.6, fontweight="bold")
    ax.legend(ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1",
              fontsize=6.8, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[Chart] Saved {out_path}")


def find_best_l3_example(arms: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Selects a real L3 visual query where Full_Pipeline hits Rank #1 and BM25_Only ranks worse."""
    bm25_map = {q["query_id"]: q for q in arms["BM25_Only"]["query_evaluations"]}
    rrf_map = {q["query_id"]: q for q in arms["RRF_Hybrid"]["query_evaluations"]}
    candidates = []
    for q in arms["Full_Pipeline"]["query_evaluations"]:
        if q["difficulty_level"] != 3 or not q["is_hit_at_1"]:
            continue
        bq = bm25_map.get(q["query_id"])
        rq = rrf_map.get(q["query_id"])
        if not bq or not rq:
            continue
        b_rank = bq["first_hit_rank"] or 99
        r_rank = rq["first_hit_rank"] or 99
        gain = (b_rank - 1) + (r_rank - 1)
        if gain > 0 and q.get("retrieved_results"):
            candidates.append((gain, q, bq, rq))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    _, fq, bq, rq = candidates[0]
    return {"full": fq, "bm25": bq, "rrf": rq}


def find_best_l4_example(arms: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Selects a real L4 hard-negative query rejected by Full_Pipeline but leaked by RRF_Hybrid."""
    rrf_map = {q["query_id"]: q for q in arms["RRF_Hybrid"]["query_evaluations"]}
    for q in arms["Full_Pipeline"]["query_evaluations"]:
        if q["difficulty_level"] != 4:
            continue
        if len(q.get("retrieved_results", [])) == 0:
            rq = rrf_map.get(q["query_id"])
            if rq and len(rq.get("retrieved_results", [])) > 0:
                return {"full": q, "rrf": rq}
    return None


def render_fig7a(example: Dict[str, Any], out_path: str, image_data_dir: str, api_base: str):
    fq, bq = example["full"], example["bm25"]
    f_top = fq["retrieved_results"][0]
    b_top = bq["retrieved_results"][0] if bq.get("retrieved_results") else None

    W, H = 920, 620
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = pick_bold_font(24)
    f_hdr = pick_bold_font(20)
    f_body = pick_cjk_font(17)
    f_small = pick_cjk_font(15)

    # Query banner
    draw.rounded_rectangle([18, 14, W - 18, 114], radius=10, fill=(239, 246, 255), outline=(59, 130, 246), width=2)
    draw.text((34, 24), f"L3 Visual Query ({fq['query_id']})", fill=(30, 64, 175), font=f_title)
    q_lines = wrap_text(draw, fq["query"], f_body, W - 76, max_lines=2)
    for i, line in enumerate(q_lines):
        draw.text((34, 58 + i * 24), line, fill=(15, 23, 42), font=f_body)

    # Two comparison cards
    card_w = (W - 54) // 2
    y_top, y_bot = 132, H - 18

    # Left: BM25_Only
    x0 = 18
    draw.rounded_rectangle([x0, y_top, x0 + card_w, y_bot], radius=10, fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    b_rank = bq["first_hit_rank"]
    b_badge = f"BM25_Only  |  GT Rank: {b_rank if b_rank else 'MISS (>10)'}"
    draw.text((x0 + 16, y_top + 12), b_badge, fill=(153, 27, 27), font=f_hdr)
    if b_top:
        im_b = load_image_for_id(b_top["image_id"], b_top.get("image_url", ""), image_data_dir, api_base)
        if im_b:
            canvas.paste(fit_thumb(im_b, card_w - 32, 330), (x0 + 16, y_top + 50))
        else:
            draw.rectangle([x0 + 16, y_top + 50, x0 + card_w - 16, y_top + 380], fill=(226, 232, 240))
            draw.text((x0 + 80, y_top + 200), f"Image: {b_top['image_id']}", fill=(51, 65, 85), font=f_body)
        status = "HIT (GT)" if b_top["is_hit"] else "WRONG RANK #1"
        draw.text((x0 + 16, y_top + 392), f"Top-1: {status}", fill=(185, 28, 28) if not b_top["is_hit"] else (22, 101, 52), font=f_hdr)
        t_lines = wrap_text(draw, b_top.get("figure_title") or b_top.get("doc_name", ""), f_small, card_w - 32, max_lines=2)
        for i, ln in enumerate(t_lines):
            draw.text((x0 + 16, y_top + 422 + i * 20), ln, fill=(51, 65, 85), font=f_small)

    # Right: Full_Pipeline
    x1 = x0 + card_w + 18
    draw.rounded_rectangle([x1, y_top, x1 + card_w, y_bot], radius=10, fill=(240, 253, 244), outline=(22, 163, 74), width=3)
    draw.text((x1 + 16, y_top + 12), "Full_Pipeline  |  GT Rank: #1 ✓", fill=(21, 128, 61), font=f_hdr)
    im_f = load_image_for_id(f_top["image_id"], f_top.get("image_url", ""), image_data_dir, api_base)
    if im_f:
        canvas.paste(fit_thumb(im_f, card_w - 32, 330), (x1 + 16, y_top + 50))
    else:
        draw.rectangle([x1 + 16, y_top + 50, x1 + card_w - 16, y_top + 380], fill=(220, 252, 231))
        draw.text((x1 + 80, y_top + 200), f"Image: {f_top['image_id']}", fill=(22, 101, 52), font=f_body)
    prob_str = f" (prob={f_top['rerank_prob']:.3f})" if f_top.get("rerank_prob") is not None else ""
    draw.text((x1 + 16, y_top + 392), f"Top-1: HIT (GT){prob_str}", fill=(21, 128, 61), font=f_hdr)
    t_lines = wrap_text(draw, f_top.get("figure_title") or f_top.get("doc_name", ""), f_small, card_w - 32, max_lines=2)
    for i, ln in enumerate(t_lines):
        draw.text((x1 + 16, y_top + 422 + i * 20), ln, fill=(51, 65, 85), font=f_small)

    canvas.save(out_path, dpi=(300, 300))
    print(f"[Example] Saved {out_path} (query_id={fq['query_id']})")


def render_fig7b(example: Dict[str, Any], out_path: str, image_data_dir: str, api_base: str):
    fq, rq = example["full"], example["rrf"]
    r_top = rq["retrieved_results"][0]

    W, H = 920, 620
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = pick_bold_font(24)
    f_hdr = pick_bold_font(20)
    f_big = pick_bold_font(34)
    f_body = pick_cjk_font(17)
    f_small = pick_cjk_font(15)

    # Query banner
    draw.rounded_rectangle([18, 14, W - 18, 114], radius=10, fill=(254, 242, 242), outline=(220, 38, 38), width=2)
    draw.text((34, 24), f"L4 Hard Negative Query ({fq['query_id']} — No Target in Corpus)", fill=(153, 27, 27), font=f_title)
    q_lines = wrap_text(draw, fq["query"], f_body, W - 76, max_lines=2)
    for i, line in enumerate(q_lines):
        draw.text((34, 58 + i * 24), line, fill=(15, 23, 42), font=f_body)

    card_w = (W - 54) // 2
    y_top, y_bot = 132, H - 18

    # Left: RRF_Hybrid (False Positive)
    x0 = 18
    draw.rounded_rectangle([x0, y_top, x0 + card_w, y_bot], radius=10, fill=(254, 242, 242), outline=(239, 68, 68), width=2)
    draw.text((x0 + 16, y_top + 12), f"RRF_Hybrid  |  {len(rq['retrieved_results'])} False Positives", fill=(185, 28, 28), font=f_hdr)
    im_r = load_image_for_id(r_top["image_id"], r_top.get("image_url", ""), image_data_dir, api_base)
    if im_r:
        canvas.paste(fit_thumb(im_r, card_w - 32, 330), (x0 + 16, y_top + 50))
    else:
        draw.rectangle([x0 + 16, y_top + 50, x0 + card_w - 16, y_top + 380], fill=(254, 226, 226))
        draw.text((x0 + 80, y_top + 200), f"Image: {r_top['image_id']}", fill=(153, 27, 27), font=f_body)
    draw.text((x0 + 16, y_top + 392), "Top-1: FALSE POSITIVE ✗", fill=(185, 28, 28), font=f_hdr)
    t_lines = wrap_text(draw, r_top.get("figure_title") or r_top.get("doc_name", ""), f_small, card_w - 32, max_lines=2)
    for i, ln in enumerate(t_lines):
        draw.text((x0 + 16, y_top + 422 + i * 20), ln, fill=(51, 65, 85), font=f_small)

    # Right: Full_Pipeline (Correctly Rejected)
    x1 = x0 + card_w + 18
    draw.rounded_rectangle([x1, y_top, x1 + card_w, y_bot], radius=10, fill=(240, 253, 244), outline=(22, 163, 74), width=3)
    draw.text((x1 + 16, y_top + 12), "Full_Pipeline  |  Correctly Rejected ✓", fill=(21, 128, 61), font=f_hdr)
    draw.rounded_rectangle([x1 + 26, y_top + 70, x1 + card_w - 26, y_top + 370], radius=12, fill=(220, 252, 231), outline=(34, 197, 94), width=2)
    draw.text((x1 + 78, y_top + 168), "0 Results Returned", fill=(21, 128, 61), font=f_big)
    sub_lines = [
        "Blocked by Two-Route Cross-Verification:",
        "• Route 1 title/visual gate rejected mismatches",
        "• Route 2 context & subject guard blocked OOD hits",
    ]
    for i, ln in enumerate(sub_lines):
        draw.text((x1 + 44, y_top + 235 + i * 26), ln, fill=(20, 83, 45), font=f_small)
    draw.text((x1 + 16, y_top + 392), "Outcome: TRUE REJECTION ✓", fill=(21, 128, 61), font=f_hdr)
    draw.text((x1 + 16, y_top + 422), "L4 Rejection: 68.09% (vs. 0.00% RRF_Hybrid)", fill=(51, 65, 85), font=f_small)

    canvas.save(out_path, dpi=(300, 300))
    print(f"[Example] Saved {out_path} (query_id={fq['query_id']})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Path to benchmark report JSON")
    parser.add_argument("--image-data", default=DEFAULT_IMAGE_DATA, help="Path to image_data directory")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="Fallback FastAPI base URL")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    setup_matplotlib_style()

    print(f"[Charts] Loading report: {args.report}")
    with open(args.report, "r", encoding="utf-8") as f:
        report = json.load(f)
    arms = report["arms"]

    plot_fig5_overall(arms, os.path.join(args.out_dir, "fig5_ablation_overall.png"))
    plot_fig6a_per_level(arms, os.path.join(args.out_dir, "fig6a_per_level_and_l4.png"))
    plot_fig6b_latency(arms, os.path.join(args.out_dir, "fig6b_latency_comparison.png"))

    ex_l3 = find_best_l3_example(arms)
    if ex_l3:
        render_fig7a(ex_l3, os.path.join(args.out_dir, "fig7a_visual_hit_example.png"), args.image_data, args.api_base)
    else:
        print("[Warning] No L3 improvement example found.")

    ex_l4 = find_best_l4_example(arms)
    if ex_l4:
        render_fig7b(ex_l4, os.path.join(args.out_dir, "fig7b_false_positive_suppression.png"), args.image_data, args.api_base)
    else:
        print("[Warning] No L4 rejection example found.")

    print("[Done] All poster charts and qualitative examples generated in:", args.out_dir)


if __name__ == "__main__":
    main()
