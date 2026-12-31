# Poster Assets (`poster_assets/`)

因為目前環境的終端機執行器遭遇 NFS 殘留執行檔錯誤（`fork/exec ... operation not permitted`），以下提供兩個可直接執行的腳本，一鍵產生海報所需的全部 300 DPI PNG 圖片（並自動對應到 `poster_draft.html` 的 `<img>` 路徑）。

## 1. 產生所有圖檔

```bash
# Fig 2：對「苗栗區農業專訊第75期(10509).pdf」第 4、5 頁執行 PP-DocLayout_plus-L 標框
./venv_paddle/bin/python poster_assets/generate_fig2_layout.py

# Fig 5 / Fig 6(a) / Fig 6(b) / Fig 7(a) / Fig 7(b)：讀取 report_20261207_two_route.json 繪圖與抓取實例圖
./venv/bin/python poster_assets/generate_charts_and_examples.py
```

## 2. 產出檔名對照表

| 海報編號 | 輸出檔名 | 說明 |
| :--- | :--- | :--- |
| `Fig 1` | `fig1_system_workflow.jpg` | 雙虛擬環境離線／線上系統流程圖（AI 生成完成，請複製下方路徑） |
| `Fig 2` | `fig2_layout_pages_4_5.png` | 苗栗區農業專訊第 75 期第 4、5 頁 `PP-DocLayout_plus-L` 標框合圖（另有單頁 `fig2_layout_page4.png`、`fig2_layout_page5.png`） |
| `Fig 3` | `fig3_context_binding.jpg` | 圖文綁定、同欄距離懲罰、±2 頁正文引用與 OCR 容錯示意圖（AI 生成完成，請複製下方路徑） |
| `Fig 4` | *(手動截圖)* `fig4_web_ui.png` | 瀏覽器開啟 `http://localhost:25643` 截圖（建議含雙軌模式切換與分數徽章） |
| `Fig 5` | `fig5_ablation_overall.png` | 5 組消融實驗整體表現群組長條圖（Hit@1 / Hit@3 / Hit@5 / MRR@10 / nDCG@10） |
| `Fig 6(a)` | `fig6a_per_level_and_l4.png` | 各難度準確率對比圖（L1/L2/L3 Hit@1 + L4 Hard-Negative Rejection Accuracy） |
| `Fig 6(b)` | `fig6b_latency_comparison.png` | 5 組消融查詢延遲對比圖（P50 / Mean / P95, ms） |
| `Fig 7(a)` | `fig7a_visual_hit_example.png` | L3 視覺描述查詢實例對照圖（`BM25_Only` vs `Full_Pipeline` Rank #1） |
| `Fig 7(b)` | `fig7b_false_positive_suppression.png` | L4 硬負樣本攔截對照圖（`RRF_Hybrid` 誤中 vs `Full_Pipeline` 0 筆拒檢） |

## 3. 示意圖 AI 圖片生成 Prompt（可直接複製至 Nano Banana / Midjourney / ChatGPT）

### Prompt A — Fig 1：Dual-Environment System Workflow
```text
Create a clean, flat, publication-grade academic schematic diagram on a pure white background (#FFFFFF) for a National Taiwan University Biomechatronics Engineering research poster. Vertical portrait layout (3:5 aspect ratio). Top section inside a soft light-blue dashed border labeled "Offline Pipeline (Dual-venv)": top-to-bottom rounded rectangles connected by thin dark arrows — (1) "Raw Agricultural PDFs" (subtitle "PyMuPDF 300 DPI"), (2) "Phase 1: venv_paddle" (subtitle "PP-DocLayout_plus-L • xref ≥60% / 400 DPI • PaddleOCR"), (3) "Phase 2: venv (Search)" (subtitle "BM25 • BGE Dense 512-d • Qwen3-VL 2048-d"). Arrow leads to an amber box "Index Cache & Metadata (.pkl, .npz, PNG, metadata.json)". Bottom section inside a soft light-green dashed border labeled "Online Service (FastAPI)" with two side-by-side white cards: left "Route 1: Text (BM25 + Dense + RRF → Title / Visual Gate)" and right "Route 2: Visual (Qwen3-VL Recall → Context Verify)". Both merge into a green output box "Cross-Verified Ranking (Dedup + Guards → Web UI)". Crisp academic sans/serif font, minimal IEEE/Nature figure aesthetic, high contrast, generous whitespace, no watermarks.
```

### Prompt B — Fig 3：Figure-Context Binding & OCR Fallback
```text
Create a clean, flat, publication-grade academic schematic diagram on a pure white background (#FFFFFF) showing "Figure-Context Binding & OCR Fallback" for a scientific PDF image extraction poster. 4:3 landscape aspect ratio. Left half: a stylized two-column scientific PDF page with a blue box around a tomato leaf photo labeled "image", an orange box below labeled "figure_title (≤0.22× diag.)", three light-green boxes in the same column labeled "Top-3 Same-Column Texts (3× cross-col. penalty)", and a purple dashed arrow from an adjacent page icon labeled "±2 Page Cross-References". Right half: a clean vertical decision flowchart connecting text boxes — "Native PDF Text" → diamond "Garbled? (<0.6)" → YES branch to muted red box "PaddleOCR Fallback", NO branch to green box "Clean Text → metadata.json". Crisp thin arrows, muted academic palette (blue #2563EB, orange #F59E0B, green #16A34A, purple #7C3AED), sharp readable typography, pure white background, no watermarks.
```
