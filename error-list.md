從最新一份 250 題測試報告 [benchmark_report.json](file:///home/nas2/Workspace/David/pdf-image-extractor-2/benchmark/benchmark_report.json) 與即時探測結果來看，`Full_Pipeline`（`score_threshold = 0.80`）的 False Positive（FP）現象相當嚴重，而且**單靠調高 `rerank_prob` 門檻無法解決**。以下是詳細的觀察統計、成因拆解與對應預防方案：

---

### 一、False Positive 實測數據觀察

在 47 題不應回傳圖片的 Level 4 困難負例中：

- **整體假陽性率（FPR）高達 `68.09%`（32 / 47 題誤吐圖片）**，拒答準確率（Rejection Accuracy）僅 `31.91%`。
- 無重排的對照組（`BM25_Only`、`Dense_Only`、`RRF_Hybrid`）更是 **47 / 47 全數誤吐（FPR = 100%）**：探測顯示即便是 47 題負例中最低分的 `RAG2_0244`，其 `context_sim` 也有 **`0.473`**，高於目前 [models.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/models.py#L88-L93) 的預設 `dense_threshold = 0.45`，導致向量門檻在農業領域文本中幾乎沒有任何過濾能力。
- **各負例類型 FP 發生率（`Full_Pipeline`）**：
  - `pure_text_no_image`（純文字公式／劑量／規範）：**11 / 12 誤吐（91.7%）**，`rerank_prob` 介於 `0.8262 ~ 0.9999`
  - `in_corpus_near_miss`（同語料但作物／病蟲／圖種不對）：**8 / 10 誤吐（80.0%）**，`rerank_prob` 介於 `0.8059 ~ 0.9786`
  - `numeric_table_lookup`（原文純文字統計表）：**10 / 13 誤吐（76.9%）**，`rerank_prob` 介於 `0.9184 ~ 0.9996`
  - `unextracted_chart_gap`（未抽取的折線／柱狀統計圖）：**1 / 4 誤吐（25.0%）**（如 `RAG2_0230` 達 `0.9918`）
  - `out_of_corpus_agri_ood`（完全在 50 份 PDF 之外的領域查詢）：**2 / 8 誤吐（25.0%）**（`0.8020`、`0.8283`）
- **驚人的分數重疊與失真**：
  - 這 32 題 Level 4 FP 的 `rerank_prob` **中位數高達 `0.9860`（p75 = `0.9954`，最高 `0.9999`）**，已完全與 Level 1 正向題（中位 `0.9996`）和 Level 2（中位 `0.9879`）重疊；而 Level 3 正向視覺描寫題卻在 `0.80` 門檻下被大量錯殺（21 / 63 題回傳空集合，Hit@5 從 `Dense_Only` 的 `0.746` 跌至 `0.5714`）。
  - 另外，在原本應該正確的 Level 1–3 正向查詢裡，也有 **41 題回傳的 Top-1 是錯誤圖片**（L1 錯 6 題、L2 錯 23 題、L3 錯 12 題，且 `rerank_prob` 同樣高達 `0.86 ~ 0.9999`）。

---

### 二、五大核心成因分析

#### 1. Cross-Encoder 評分的是「長篇周邊內文」，把『頁內話題相關』誤判成『圖片符合』（最主要成因）

- 在 [models.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/models.py#L46-L68) 與 [reranker.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/reranker.py#L45-L50) 中，送給 `BAAI/bge-reranker-base` 的文本是整段串接字串：
  `圖題: {figure_title} | 內文: {surrounding_texts}`（上限 500 字元）。
- `bge-reranker-base` 本質是「問題–文章段落」相關性分類器。只要同一頁或鄰近段落剛好出現任意一張配圖，該圖的 `surrounding_texts` 就會帶入整頁知識文字。使用者明明是問**純文字劑量公式**或**純文字表格數據**，Reranker 看到「段落內容能回答問題」，就直接打出 **0.99+ 的假高分**（32 題 FP 中有 **24 題（75%）** 都是這樣被**同一份 PDF 內的無關鄰近圖片**截胡）。
- **代表案例**：
  - `RAG2_0221`（小果番茄「每公頃種子公克數與穴盤數量計算」）→ 誤抓無圖題的 `OjqgeaQACA_image_0014`，`rerank_prob = 0.9999`、`bm25 = 49.40`，但其 `caption_sim` 僅 `0.289`。
  - `RAG2_0232`（魚菜共生「硝化菌反應方程式」）→ 誤抓同頁附近的「自動餵食器 (`Wh13bSpYJn_image_0020`)」，`rerank_prob = 0.9902`，`caption_sim` 僅 `0.387`。

#### 2. 缺失圖題 (`figure_title == ''`) 與小型裝飾圖未在建庫與評分層被區別對待

- **32 題 L4 FP 中有 10 題（31.25%）Top-1 圖片的 `figure_title` 完全是空的**。探測顯示這些無圖題圖的 `caption_sim` 僅落在 **`0.271 ~ 0.374`**，卻靠高 `context_sim`（`0.61 ~ 0.75`）與長內文 BM25 混進重排，最後拿到 `0.826 ~ 0.9999`。
- 同時，[data_loader.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/data_loader.py#L56-L95) 未檢查圖片實際像素寬高或裝飾屬性，導致尺寸僅 `146×145 px` 的微圖示 `0P8kPnO5lR_image_0002` 因掛在第 1 頁書名旁，在 `RAG2_0240` 拿下 `rerank_prob = 0.9680`（`caption_sim = 0.298`）。

#### 3. 缺乏「視覺載體／模態類型」區辨能力（表格 vs 照片 vs 統計折線）

- 當查詢明確要求「**表 1／表 2**」、「**統計柱狀圖**」、「**Loss 曲線**」、「**SEM 電子顯微切面**」，但檢索系統只做通用關鍵字與語意近似匹配時，就會把同作物的**田間照片或流程圖**當成答案吐出，甚至無視兩者標籤明顯衝突：
  - `RAG2_0213`（問 `表1 表2 生物炭 紅豆 土壤分析結果`）→ 吐出 `圖8. 紅豆不同處理收穫調查生長情況`（`prob = 0.9990`）。
  - `RAG2_0219`（問 `表二 碳排放盤查表`）→ 吐出 `圖二、金鑽鳳梨生命週期流程圖`（`prob = 0.9996`）。
  - `RAG2_0230`（問 `甘藍產量統計顯著性柱狀圖`）→ 吐出 `圖5、甘藍剖面照片`（`prob = 0.9918`）。

#### 4. 「局部關鍵詞劫持」與未納入文件主題背景導致跨作物／跨主題錯抓

- 在 [models.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/models.py#L46-L67) 刻意把 `doc_name` 排除在索引文字之外（`without document source bias`），雖然避免了書名壓過內文，卻也造成圖題短的圖片失去「屬於哪種作物／研究主題」的主詞錨點。
- 當 `in_corpus_near_miss`（**8/10 誤吐**）或 OOD 查詢出現共通病蟲或設備名詞時，系統只抓到一半關鍵詞就放行：
  - `RAG2_0237`（問「**水稻** 福壽螺 天敵鴨群」）→ 抓到《**菱角**友善栽培管理》的 `圖35. 福壽螺卵塊`（`prob = 0.9786`）。
  - `RAG2_0238`（問「**百香果** 病毒病 畸形果」）→ 抓到《**小果番茄**》的 `斑點萎凋病毒與黃化捲葉病毒病`（`prob = 0.8627`）。
  - `RAG2_0243`（OOD 問「**高山烏龍茶 防霜害 風扇**」）→ 抓到《**溫網室搭建**》的 `圖1.11 風扇水牆`（`prob = 0.8020`）。

#### 5. `_passes_threshold()` 在啟用 Reranker 時丟棄所有其他通道訊號

- 查看 [engine.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/engine.py#L333-L356)：只要 `enable_rerank=True`，系統就**只檢查單一數值 `rerank_prob >= score_threshold`**，把已經算好且免額外延遲的 `caption_sim`、`context_sim`、`bm25_score` 全部丟掉。
- 對照實測分佈：L1/L2/L3 Top-1 命中的 `caption_sim` 中位數分別是 **`0.841` / `0.708` / `0.714`**，而 L4 中無圖題 FP 的 `caption_sim` 只有 **`0.27 ~ 0.38`**、OOD FP 的 `caption_sim` 也多僅 **`0.55 ~ 0.60`**，但單一 `rerank_prob` 門檻完全利用不到這個強烈區辨訊號。

---

### 三、具體預防與改善對策（依優先級排序）

#### P0：立即可做・建庫淨化與多訊號門檻（不換模型即可見效）

1. **入庫前尺寸與裝飾圖過濾（[data_loader.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/data_loader.py)）**
   - 載入 `metadata.json` 時讀取圖片寬高（或先寫入 metadata），過濾長或寬 `< 150 px`、極端長寬比且無圖題的頁首頁尾條、以及封面/版權頁圖片（`surrounding_texts` 含 `ISBN`、`出版者` 等關鍵字且無圖題者），直接從根本消滅如 `0P8kPnO5lR_image_0002` 的誤召回。
2. **將單一 `rerank_prob` 門檻升級為「圖題保護 + 多通道聯合閘門」（[engine.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/engine.py#L333-L356)）**
   - 在 `_passes_threshold()` 同時參考 `caption_sim` 與 `rerank_prob`，並針對「有圖題」與「無圖題」採不同標準：
     - 若圖片 `figure_title` 為空（缺乏獨立圖意說明）：要求更高的 `rerank_prob`（例如 `>= 0.99`）**且**要求正文引用（`cross_references`）匹配或有足夠視覺/關鍵詞覆蓋，否則不應只因出現在長段落旁邊就被吐出。
     - 若為一般有圖題圖片：必須滿足 `(rerank_prob >= score_threshold) AND (caption_sim >= min_cap_sim)`（依分佈觀察，農業名詞圖題 `caption_sim` 在 `0.50~0.55` 以上可擋掉多數僅靠背景內文湊高分的假陽性），同時把 `dense_threshold` 的實質校準區間從無效的 `0.45`（L4 連最低分都有 `0.473`）依 `caption_sim` 重新標定。

#### P1：中核心架構・解耦 Reranker 輸入與補回主詞錨點

1. **將 Cross-Encoder 拆分為「圖題/引用核心分」與「內文佐證分」，取代整段 500 字雜燴（[reranker.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/reranker.py#L45-L58)）**
   - 不要把整段 `surrounding_texts` 直接餵給 `bge-reranker` 後產出唯一分數；而是分別或加權評分：
     - **Caption-focused 分數**：對 `[{doc_title}] 圖題: {figure_title}；引用句: {cross_references}` 打分（目前 `DataLoader` 甚至還沒把 `metadata.json` 裡的 `cross_references` 載入 [ImageDocument](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/models.py#L28-L45)，這是最貼近圖片用途的黃金欄位）。
     - **Context-focused 分數**：僅作為輔助或用於無圖題圖片，並做上限封頂或乘以折扣係數（例如 `final_prob = 0.7 * p_caption + 0.3 * p_context`），避免「問題跟鄰近第 4 段文章吻合，圖片其實在講第 1 段的東西」把分數衝到 `0.999`。
2. **注入輕量級「主題/作物前綴」防跨作物劫持（[models.py](file:///home/nas2/Workspace/David/pdf-image-extractor-2/core/models.py#L46-L67)）**
   - 不需要整篇塞入長檔名造成偏誤，而是在建立向量與 Rerank 字串時加上精簡主題標籤（例如去掉 `.pdf` 與「栽培管理技術」等通用字後的核心作物/設備名：`[菱角]`、`[小果番茄]`、`[溫網室]`）。這樣當使用者問「**水稻** 福壽螺」或「**百香果** 病毒病」時，Cross-Encoder 就會立刻看懂 `[菱角]` 與 `[小果番茄]` 的主詞衝突而主動降分。
3. **為空圖題或視覺查詢補上 VLM/CLIP 多模態雙向校驗（解決 Level 3 召回率低與無圖題誤抓）**
   - 目前系統本質仍是**「純文字對圖周圍文字」**檢索，所以 Level 3 視覺描寫題有 21/63 題被 Cross-Encoder 錯殺，且對空圖題圖片只能盲猜內文。
   - 離線建庫時可用 VLM 為每張圖（尤其 479 張 `ft=''` 的圖片）自動生成一段**客觀視覺描述 (`visual_caption`)** 納入索引，或對進入 Top-K 的候選圖以多模態向量（如 SigLIP / Chinese-CLIP）做視覺–文字餘弦相似度下限檢查，能同時大幅救援 Level 3 並封殺圖不對題的 Level 4 FP。

#### P2：NotebookLM 式 Text-RAG 系統整合層防線（源頭拒答最重要）

在實際串接純文字 RAG 時，很多 FP 其實**不該進到圖片檢索器**，建議在檢索前／檢索後加兩道輕量規則與 LLM 協作閘門：

1. **模態意圖預檢與圖題衝突過濾（Modality Guard）**：
   - 當 RAG 產生的檢索詞或使用者問題明確要求**「表一／表2.1／數據表／公式／法規條文／安全採收期」**時，直接判定為「純文字或表格需求」，預設**不觸發配圖**；若非圖表不可，也在後處理過濾「查詢找 `表X`/`折線圖`/`顯微`，但候選圖片 `figure_title` 開頭明確為 `圖Y.`（且非統計圖）」的矛盾結果（可一舉消除上述大多數 `numeric_table_lookup` 誤判）。
2. **主體關鍵實體一致性檢核（Entity Consistency Check）**：
   - 強制核對查詢中的**核心作物或專用名詞**（如「玉米」、「百香果」、「酪梨」、「高山茶」）是否出現在候選圖片所屬文件的核心主題或其文字欄位中；若核心目標作物根本不在該候選文件裡（例如問「百香果」卻回傳「小果番茄」），直接拒答。
3. **結合 Text-RAG 來源文件範圍鎖定（搭配之前討論的文件白名單）**：
   - 雖然鎖定 `source_doc` 能消除跨文件 OOD 與跨作物 FP，但要注意 **32 題 FP 中有 24 題就發生在「同一份文件內」**；因此「文件範圍過濾」必須搭配前述的 **Caption 解耦評分 + 模態/表格拒答閘門** 才會真正有效。

---

如果您需要，我可以直接在目前程式碼中針對 **P0（尺寸清洗、`cross_references` 載入與多通道閾值）** 或 **P1（圖題／內文雙軌 Rerank 與主詞標籤注入）** 進行實作，並再跑一次 250 題 Benchmark 驗證 FPR 與 Hit@1 / Level 3 的實際變化。
