# Paper Agent v2 升級計畫

> 這是開工前的原始計畫，保留作為紀錄。實際做法與結果以 [README](../README.md) 和 [decisions.md](decisions.md) 為準，主要差異：微調改在 Kaggle T4 跑（Colab notebook 保留為備用，D33）、介面做成六頁、沒有做 GIF、階段 4 拆成 PR #6 與 #7、另有收尾 PR #10。

> 狀態：**已確認**（全部採用建議：Qdrant、重寫 Streamlit、`claude-opus-5-5`、由 Claude 撰寫候選題、舊版移到 `legacy/`）。
> 本文件裡的時間都是**預估**；評測、微調、延遲的數字一律等實際跑出結果檔才寫進 README，還沒跑的標「未測」。

## 0. 定位：和 EMC-OPS 的區隔

EMC-OPS 已經展示 FastAPI + RAG + MCP。這個作品的主軸改成三件事：

1. **研究論文領域的 RAG**：引用要精確到「論文 + 頁碼」，證據不足時拒答。
2. **可量化的改善**：每一個 RAG 設計選擇（切塊、混合檢索、reranker、微調）都有評測數字支撐，而且結果可以重跑。
3. **多步驟 Agent**：搜尋 arXiv → 下載 → 建索引 → 比較多篇 → 產出報告，每一步都能檢視。

MCP 不放進這個作品，避免和 EMC-OPS 重複。

---

## 1. 架構圖

```mermaid
flowchart TB
    subgraph UI[Streamlit UI]
        Q[問答 + 引用]
        AG[Agent 步驟檢視]
        EV[評測 / 微調結果]
        TR[查詢紀錄：延遲 / token / 成本]
    end

    UI -->|HTTP + SSE| API[FastAPI]

    subgraph Core[paperrag 核心套件]
        ING[Ingestion<br/>arXiv 下載 → PyMuPDF 逐頁解析 → 切塊]
        RET[Hybrid Retriever<br/>BM25 sparse + dense → RRF]
        RR[Cross-encoder Reranker]
        GEN[Answer Generator<br/>強制引用 chunk id + 拒答規則]
        AGT[Agent Loop<br/>provider 無關的 tool calling]
        LLM[LLM Provider 介面<br/>OpenAI / Anthropic / Ollama / Fake]
        OBS[Tracer<br/>延遲 / token / 成本 / 檢索段落]
    end

    API --> GEN
    API --> AGT
    AGT -->|tools| ING
    AGT -->|tools| RET
    AGT -->|tools| GEN
    GEN --> RET --> RR
    GEN --> LLM
    AGT --> LLM
    GEN & AGT --> OBS

    RET <--> QD[(Qdrant<br/>dense + sparse 向量)]
    ING --> QD
    ING --> PG[(PostgreSQL<br/>論文 / chunk 中繼資料 / traces / eval runs)]
    OBS --> PG

    subgraph Offline[離線流程（CLI）]
        DS[evals/ 評測集<br/>arXiv ID + 題目 + 證據]
        RUN[paperrag eval retrieval / answer]
        NB[Colab notebook<br/>微調 bge-small]
    end
    RUN --> RET
    RUN --> GEN
    NB -->|results zip| RUN
```

`docker compose up` 啟動四個服務：`api`、`ui`、`qdrant`、`postgres`。`ollama` 放在選用的 compose profile。

---

## 2. 技術選擇與理由

| 項目 | 選擇 | 理由 | 考慮過的替代方案 |
| --- | --- | --- | --- |
| 向量資料庫 | **Qdrant**（建議） | ① 原生支援 sparse 向量（BM25）與 dense 向量的混合查詢，伺服器端做 RRF 融合，混合檢索不必自己實作；② 同一個 collection 可放多組 named vectors，「原始 embedding」和「微調後 embedding」能並存，A/B 評測切換只需改參數；③ payload filter 可依 `arxiv_id` 限定範圍，Agent 比較指定論文時會用到 | **pgvector**：只用一個資料庫、運維最簡單；但 Postgres 內建全文檢索不是 BM25（要 BM25 得另裝 ParadeDB 擴充），而且多組向量要開多個欄位或多張表。論文規模（數十到數百篇）兩者效能都不是瓶頸，所以決定因素是混合檢索與 A/B 切換的方便程度 |
| 中繼資料、traces | **PostgreSQL**（沿用） | 論文、chunk、查詢紀錄、評測執行紀錄需要關聯查詢，例如「哪些查詢延遲高、檢索到哪些段落」 | SQLite：不適合 compose 多服務共用 |
| Embedding | **BAAI/bge-small-en-v1.5**（384 維） | 小（約 33M 參數），T4 上幾分鐘內就能微調完；CPU 推論也夠快，demo 不需要 GPU | e5-small-v2：大小相近。選 bge 是因為它的 query instruction 用法單純；e5 可列為之後的比較對象 |
| Reranker | **cross-encoder/ms-marco-MiniLM-L-6-v2** | 約 22M 參數，CPU 能跑；可設定替換成 bge-reranker-base | bge-reranker-v2-m3：品質較好，但約 568M 參數，CPU 太慢 |
| PDF 解析 | **PyMuPDF**（沿用） | 逐頁取文字，頁碼可以直接帶進 chunk | GROBID：結構化較好但要多一個 Java 服務；列在「下一步」 |
| 切塊 | **section-aware 遞迴切塊**為預設，並在評測中比較 3 種策略 | 見 §3.3 | — |
| LLM | 自寫 **Provider 介面**：OpenAI、Anthropic、Ollama、Fake | 以 `LLM_PROVIDER` / `LLM_MODEL` 環境變數切換。三家的 tool calling 格式不同，介面負責統一成同一種 `ToolCall` 結構。Fake provider 讓 CI 不需要 key | LangChain / LiteLLM：可省去轉接層，但面試時「自己處理三家 tool calling 差異」本身就是可以談的工程點，而且依賴少、好測試 |
| Agent | **自寫 tool-calling loop**（約 200 行） | 要能換供應商、每一步存進 trace、限制最大步數與預算、用腳本化的 Fake LLM 做確定性測試 | LangGraph：功能多但這裡用不到；Anthropic Managed Agents：只支援 Claude，不符合供應商可切換的需求 |
| API | **FastAPI** + SSE 串流 | 問答串流的事件依序為 `retrieval` → `token` → `citations` → `done`；Agent 串流每一步的 `step` 事件 | WebSocket：單向串流用 SSE 就夠 |
| UI | **重寫 Streamlit**，改成 API 的 client（建議） | 全 Python、開發快；分成「問答」「Agent」「評測」「Traces」四頁 | Next.js：外觀較好，但會多花 1–2 天。如果 EMC-OPS 已經是 React 前端，這裡用 Streamlit 反而可以把重點留在評測 |
| 可觀測性 | 自寫 Tracer 存進 Postgres，UI 顯示 | 每次查詢記錄各階段延遲、token、成本（依 `pricing.yaml`，並註明價格來源網址與日期）、檢索到的段落與分數 | Langfuse / OpenTelemetry：需要多一個服務；README 會說明如何接上 |
| CI | GitHub Actions：ruff + pytest + docker build + 小型檢索評測（fixture 語料、離線） | 每個 PR 都證明「能建、能測、檢索指標沒退步」 | — |

### LLM 預設模型（都可用環境變數覆寫）
- OpenAI：`gpt-6-luna`（先前已對照官方文件確認）。
- Anthropic：`claude-opus-5-5`（Anthropic 目前的預設建議）。這個模型不接受 `temperature`，thinking 一律開啟，用 `effort` 控制。若想壓低評測成本可改成 `claude-haiku-5-5`，由你決定。
- Ollama：實作時再到 Ollama 官方模型頁確認名稱，不先寫死。

---

## 3. RAG 設計

### 3.1 流程
query → BM25 + dense 各取 top 50 → RRF 融合 → cross-encoder 重排取 top 8 → LLM 依編號引用回答。

### 3.2 引用與拒答
- 每個 chunk 帶有 `arxiv_id`、`page_start`–`page_end`、`section` 和穩定的 `chunk_id`。
- prompt 要求每一句陳述都標註 `[chunk_id]`。回傳後由程式驗證：引用的 id 必須在這次的檢索結果中，否則移除該引用並標記，數量會計入評測。UI 顯示成「論文標題 p.5」，可展開看原文。
- 拒答有兩層：
  - ① **檢索層**：reranker 最高分低於門檻時，直接回答「找不到足夠證據」。門檻用評測集裡「無解題」的分數分布校準，校準過程記錄在結果檔。
  - ② **生成層**：模型可以輸出 `INSUFFICIENT_EVIDENCE`。

### 3.3 切塊策略比較（評測會跑這 3 種）
1. 固定 256 token、重疊 32。
2. 固定 512 token、重疊 64。
3. **section-aware**：依 PDF 標題切段，再遞迴切到約 400 token 以內，不跨章節。

---

## 4. 評測設計

### 4.1 評測集（`evals/`）
- **語料**：25 篇 arXiv 論文，主題為 RAG、檢索、LLM 評測相關，與本作品主題一致。只存 `arxiv_id` 與版本（例如 `2401.12345v2`），執行時才下載並驗證 SHA256，確保重跑時是同一份 PDF。
- **題目**：約 80 題。
  - 約 60 題單篇事實或方法題。
  - 約 10 題跨篇比較題。
  - 約 10 題**無解題**：語料中沒有答案，用來測拒答。
- **每題存放**：`question`、`answer`、`evidence: [{arxiv_id, page, quote}]`、`type`、`author`（`llm-candidate` / `human`）、`review_status`。
- **Gold 標註與切塊策略無關**：判定相關的依據是「chunk 文字是否包含 evidence quote」，而不是寫死 chunk id。因此換切塊策略時，評測集不需要重標，3 種策略才能公平比較。這是面試時可以講的設計點。

### 4.2 題目怎麼產生、怎麼抽查品質
1. **候選題由 LLM 產生**：我會在這個 session 直接讀論文頁面撰寫候選題，因此不需要你的 key；檔案會標註 `author: llm-candidate`。
2. **自動檢查**（`paperrag eval validate`，CI 也會跑）：
   - quote 在該頁文字中能逐字找到（經空白與連字號正規化）。
   - 答案不是 quote 的逐字複製。
   - 題目之間去重。
   - 無解題附 `absent_terms`，這些詞不能出現在 25 篇的任何位置（實作時改成精確的全文比對，比 BM25 分數門檻更嚴格，也不需要另外調門檻）。
3. **人工抽查**：由你分層抽 20%（每種題型都抽到），依 checklist 判斷「題目清楚、答案正確、證據充分」，直接填在 `evals/review_sample.csv`（方法見 [eval-review.md](eval-review.md)）。抽查不合格率超過 10% 時，重新審該題型的全部題目。README 會寫出抽查比例與結果。

### 4.3 指標
- **檢索**（在這個環境就能跑，不需要 LLM key）：
  - Recall@1/5/10、MRR@10、nDCG@10（二元相關）。
  - 比較組合：BM25 only / dense only / hybrid / hybrid + reranker，以及 3 種切塊策略。
- **回答品質**（需要 LLM；實際用 Groq 免費額度在這個環境跑，見 decisions D18）：
  - **引用正確率**：被引用的 chunk 中，確實支持該句的比例。先用規則判斷是否和 gold evidence 重疊，其餘交給 LLM judge。
  - **忠實度**：把回答拆成陳述，由 LLM judge 逐條檢查是否被引用文字支持。
  - **拒答**：無解題的正確拒答率，以及有解題的誤拒率。
  - judge 模型和生成模型分開設定，結果檔記錄兩者名稱，降低模型偏好自己答案的偏誤。
- **結果檔**：每次執行輸出 `results/<kind>/<run_id>/metrics.json` 與 `config.json`（模型、切塊、commit SHA）。README 的每個數字都附上檔案連結。

---

## 5. 微調設計（bge-small，Colab T4）

- **資料切分依論文**：
  - **test**：§4 的 25 篇評測論文，完全不參與訓練。
  - **train**：另外約 120 篇同領域 arXiv 論文。
  - **val**：約 15 篇，用來選 epoch 與學習率。
  - 程式會檢查三組的 `arxiv_id` 沒有交集，CI 也會跑這項檢查。
- **訓練資料**（實作：每個段落 1 個問題，預設用 Colab 上的 Qwen2.5-1.5B 產生，見 decisions D27）：對 train 論文的 chunk 用 LLM 產生 1–2 個研究者式問題，組成（query, passage）配對，再用原始 bge-small 挖出 hard negative，並排除同一個 chunk。產生問題需要 LLM key，在 Colab 用你的 key 跑；notebook 也提供用 Colab 本機開源模型產生的選項，不需要 key，但品質可能較差。
- **訓練**：sentence-transformers `SentenceTransformerTrainer` + `MultipleNegativesRankingLoss`、fp16、batch 64、1–3 epoch，依 val 的 MRR 選最佳。
- **比較**（在 test 上，使用和 repo 同一份評測程式）：

  | 設定 | Recall@1/5/10 | MRR@10 |
  | --- | --- | --- |
  | 原始 bge-small | 見 README | 見 README |
  | 微調後 | 見 README | 見 README |
  | 微調後 + reranker | 見 README | 見 README |

  另外跑 **hybrid（BM25 + 微調）** 作為參考組。
- **回傳 zip**：`finetune_results.zip`，內容為 metrics.json、訓練 log、config、split 清單。模型權重不放 zip；確認後再推到你的 Hugging Face 帳號，推之前會先問你。
- **notebook 開頭會寫明**：預估執行時間、需要的東西（Colab GPU 執行階段、repo zip 或 GitHub token、選用的 LLM key、選用的 HF token）、以及每個 cell 的用途。

---

## 6. 階段與時間（每階段一個 PR）

| 階段 | 內容 | 我的工作時間（預估） | 需要你做的事 |
| --- | --- | --- | --- |
| **0** | 清除歷史大檔案 | 已完成 | — |
| **1** 骨架（PR #3） | 新的套件結構、設定、LLM provider 介面（三家 + Fake，含 tool calling 轉換）、FastAPI 骨架、docker compose、CI（ruff / pytest / docker build）。舊 Streamlit app 移到 `legacy/` 保留對照 | 2–3 小時 | 核准網路白名單（見 §7） |
| **2** RAG（PR #4，已合併） | arXiv 下載、逐頁解析、3 種切塊、Qdrant 混合檢索、reranker、引用與拒答、SSE 串流問答 | 3–4 小時 | — |
| **3** 評測（PR #5） | 25 篇語料、97 題、validate、檢索評測與回答品質評測（兩者都在這個環境實際跑完，回答用 Groq 免費額度） | 3–4 小時 | 抽查 20 題（約 30–40 分鐘）。回答評測已在這裡跑完，不需要回傳 zip |
| **4** 微調（PR #6） | 訓練資料產生、split 檢查、Colab notebook、結果匯入與比較表 | 2–3 小時 | 跑 Colab（約 40–60 分鐘，多數是等待），回傳 `finetune_results.zip`；決定是否推到 HF |
| **5** Agent（PR #8） | tool calling 多步流程、步驟 trace、SSE、確定性測試（腳本化 Fake LLM）；如果你有提供 key，再附一次真實 run 的 trace | 3 小時 | （選用）用你的 key 跑一次 demo run，回傳 trace zip |
| **6** 介面與文件（PR #9） | Streamlit 四頁、Traces 頁、README 產品頁、`docs/interview-notes.md`、截圖與 GIF | 2–3 小時 | — |

說明：我的時間指的是這個 session 實際工作的時間。總數預估約 15–20 小時，會分散在多次對話完成。

---

## 7. 執行環境需求
這個環境目前擋掉 Hugging Face（下載模型）和 arXiv（下載 PDF）。各階段需要時，我會申請把 `huggingface.co`（以及模型檔實際下載用的 CDN 網域）、`arxiv.org`、`export.arxiv.org` 加進環境白名單，每次都會跳出核准提示給你。沒有這些網域的話，檢索評測就無法在這裡實際跑出數字。

## 8. 需要你確認的決定
1. 向量資料庫：**Qdrant**（建議），還是 pgvector？
2. UI：**重寫 Streamlit**（建議），還是改用 Next.js（多約 1–2 天）？
3. Anthropic 預設模型：`claude-opus-5-5`，還是評測時改用較便宜的 `claude-haiku-5-5`？
4. 評測題目：由我在這個 session 撰寫候選題（建議，不需要 key），還是在你那邊用 LLM 產生？
5. 舊 Streamlit app：移到 `legacy/` 保留對照（建議），還是直接刪除？
