# paperrag

[![ci](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml)

一個專注研究論文的 RAG 與 Agent 系統：混合檢索、引用到論文與頁碼、證據不足時拒答，並用可重跑的評測集與 embedding 微調量化每個設計選擇。

> **v2 開發中**。完整計畫見 [docs/PLAN.md](docs/PLAN.md)，各階段以獨立 PR 交付。2025 年的第一版保留在 [legacy/](legacy/)。

## 進度

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 1 | 骨架：LLM provider 介面（OpenAI / Anthropic / Ollama / Fake）、FastAPI 串流、docker compose、CI | 完成（PR #3） |
| 2 | RAG：arXiv 下載、逐頁解析、3 種切塊、Qdrant 混合檢索（BM25 + dense，RRF）、cross-encoder rerank、引用到論文與頁碼、兩層拒答、SSE 問答 | 完成（PR #4） |
| 3 | 評測：25 篇鎖定版本的論文、97 題（含 15 題無解題）、檢索指標與信賴區間、拒答門檻校準、回答品質（規則 + LLM judge）、OpenAI 相容 provider（Groq 免費額度） | 本 PR |
| 4 | embedding 微調（Colab） | 未開始 |
| 5 | 多步驟 Agent | 未開始 |
| 6 | 介面、README 產品頁、面試筆記 | 未開始 |

評測數字見下方[評測](#評測)，每個數字都連到產生它的結果檔。微調的數字還**未測**。

## Quick start

```bash
cp .env.example .env   # 不填任何 key 也能啟動：預設 LLM_PROVIDER=fake
docker compose up --build
```

- API：http://localhost:8000/docs
- UI：http://localhost:8501
- 換成真實模型：在 `.env` 設定 `LLM_PROVIDER=openai`、`anthropic`、`ollama` 或 `openai_compatible`（例如免費的 Groq，設定見[評測](#免費跑回答評測groq)），並填入對應的 key。
- 本機 Ollama：`docker compose --profile ollama up`，之後執行 `docker compose exec ollama ollama pull llama3.2`。

加入論文並提問（UI 的 Papers / Ask 分頁也可以操作）：

```bash
curl -X POST localhost:8000/v1/papers -H 'content-type: application/json' \
  -d '{"arxiv_ids": ["2005.11401v4", "2004.04906v3"]}'
curl -N -X POST localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How many retrieved documents does RAG-Token use for open-domain QA?"}'
```

`/v1/ask` 串流事件依序為 `retrieval`（檢索到的段落、分數、各階段耗時）→ `token` → `citations`（論文、頁碼、章節、原文）→ `done`（延遲、token、成本）。證據不足時改送 `refusal`。第一次啟動會下載 embedding 與 reranker 模型（約 130 MB），`/health/ready` 的 `models` 欄位變成 `ok` 就代表可以使用。

在主機上使用 CLI（需先 `docker compose up -d postgres qdrant`）：

```bash
uv run paperrag ingest 2005.11401v4 2004.04906v3
uv run paperrag search "batch size used to train DPR" --mode hybrid
uv run paperrag ask "What are the two RAG formulations?"
```

用你自己的 key 快速確認 provider 設定：

```bash
uv run paperrag llm-check "Summarize what RAG is in one sentence."
```

## 評測

評測集、方法與每個數字都可以重跑：

```bash
docker compose up -d postgres qdrant
uv run paperrag eval corpus        # 下載 25 篇鎖定版本的 PDF、比對 SHA256、建立評測專用索引
uv run paperrag eval validate      # 檢查 97 題：quote 在標註頁碼找得到、無解題真的無解…
uv run paperrag eval retrieval     # 3 種切塊 × 4 種檢索，約 40 分鐘（CPU）
uv run paperrag eval answer        # 需要 LLM（見下方 Groq 設定）；免費額度每天 200k token，97 題要分兩天跑，用 --resume 接續
uv run paperrag eval report        # 由結果檔產生下方表格
```

- **語料**：[`evals/corpus.yaml`](evals/corpus.yaml)，25 篇 RAG／檢索／LLM 評測論文，只存 arXiv id、版本與 SHA256。
- **題目**：[`evals/questions.jsonl`](evals/questions.jsonl)，97 題：單篇 72、跨篇比較 10、無解 15。每題附「論文、頁碼、原文 quote」作為證據。題目由 LLM 撰寫（`author: llm-candidate`），自動檢查與人工抽查方法見 [docs/eval-review.md](docs/eval-review.md)。**人工抽查尚未完成**。
- **Gold 標註與切塊無關**：quote 定位到全文的字元區間，chunk 涵蓋 quote 一半以上就算相關，所以同一份題目能比較 3 種切塊策略（[D19](docs/decisions.md)）。

### 檢索

來源：[`results/retrieval/20261206-151308-f5cb572/metrics.json`](results/retrieval/20261206-151308-f5cb572/metrics.json)（commit `f5cb572`，97 題中的 82 題有解題，括號為 bootstrap 95% CI）

| 切塊 | 檢索 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 延遲 | p95 延遲 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | bm25 | 0.299 (0.21–0.40) | 0.598 (0.49–0.70) | 0.689 (0.59–0.78) | 0.444 (0.36–0.54) | 0.495 (0.41–0.58) | 2 ms | 3 ms |
| section | dense | 0.213 (0.13–0.30) | 0.508 (0.41–0.61) | 0.628 (0.53–0.73) | 0.362 (0.29–0.45) | 0.422 (0.35–0.50) | 18 ms | 34 ms |
| section | hybrid | 0.303 (0.21–0.41) | 0.646 (0.54–0.74) | 0.732 (0.64–0.82) | 0.469 (0.39–0.56) | 0.524 (0.44–0.60) | 20 ms | 26 ms |
| section | hybrid+rerank | 0.339 (0.25–0.44) | 0.720 (0.62–0.81) | 0.813 (0.73–0.89) | 0.531 (0.45–0.61) | 0.588 (0.51–0.66) | 1647 ms | 2052 ms |
| fixed256 | bm25 | 0.311 (0.22–0.41) | 0.545 (0.44–0.65) | 0.707 (0.61–0.80) | 0.440 (0.35–0.53) | 0.485 (0.40–0.58) | 2 ms | 3 ms |
| fixed256 | dense | 0.248 (0.16–0.34) | 0.553 (0.45–0.65) | 0.709 (0.62–0.80) | 0.400 (0.32–0.49) | 0.448 (0.38–0.52) | 17 ms | 26 ms |
| fixed256 | hybrid | 0.305 (0.21–0.40) | 0.667 (0.56–0.76) | 0.780 (0.69–0.86) | 0.485 (0.40–0.58) | 0.539 (0.46–0.62) | 18 ms | 24 ms |
| fixed256 | hybrid+rerank | 0.287 (0.20–0.38) | 0.632 (0.53–0.73) | 0.766 (0.68–0.85) | 0.455 (0.37–0.54) | 0.505 (0.43–0.58) | 1035 ms | 1228 ms |
| fixed512 | bm25 | 0.307 (0.21–0.40) | 0.592 (0.49–0.69) | 0.817 (0.74–0.89) | 0.476 (0.39–0.56) | 0.539 (0.46–0.61) | 2 ms | 3 ms |
| fixed512 | dense | 0.185 (0.11–0.27) | 0.535 (0.43–0.63) | 0.663 (0.55–0.76) | 0.377 (0.30–0.46) | 0.423 (0.35–0.49) | 17 ms | 25 ms |
| fixed512 | hybrid | 0.344 (0.25–0.45) | 0.669 (0.57–0.76) | 0.791 (0.70–0.87) | 0.499 (0.41–0.59) | 0.542 (0.46–0.62) | 21 ms | 42 ms |
| fixed512 | hybrid+rerank | 0.270 (0.18–0.36) | 0.679 (0.58–0.77) | 0.860 (0.79–0.92) | 0.486 (0.41–0.57) | 0.540 (0.48–0.60) | 1935 ms | 2201 ms |

拒答門檻（section + hybrid+rerank，reranker 最高分 < 3.6887 就拒答；在 dev 半數題目上選定，以下為 test 半數）：

| 切分 | 無解題正確拒答率 | 有解題誤拒率 | balanced accuracy | 題數（有解／無解） |
| --- | --- | --- | --- | --- |
| dev | 1.000 | 0.195 | 0.902 | 41／8 |
| test | 0.857 | 0.171 | 0.843 | 41／7 |

觀察（題數不到 100，信賴區間大多重疊，以下只是方向，不是顯著差異）：
- **只用 dense 在三種切塊下都最差**。bge-small 未經領域微調，這是階段 4 要改善的地方。
- **混合檢索在三種切塊下的 Recall@5 與 MRR 都高於單獨的 BM25 或 dense**，延遲只多約 20 ms。
- **reranker 對 section 切塊幫助最明顯**（Recall@10 0.732 → 0.813），對固定長度切塊則好壞參半：fixed512 的 Recall@10 最高（0.860），但 Recall@1 下降。一個**未驗證的假設**：這個 cross-encoder 最多讀 512 個 token（已確認 `max_length=512`），問題加上 512 token 的 chunk 會被截斷。
- **reranker 是延遲的主要來源**：在 4 核 CPU 上重排 50 個候選，p50 約 1–2 秒。
- 預設維持 `section` + hybrid + rerank：它和 fixed512 + rerank 的差距在信賴區間內，而 section 的 chunk 不跨章節，引用時顯示的章節名稱一定正確。

### 回答品質

**進行中，數字未測。** Groq 免費額度每個模型每天 200k token，跑到第 71 題用完（`results/answer/20261206-152257-0d2eccb/`，`metrics.json` 標示 `complete: false`）。額度回補後會用 `--resume` 接續，不重新產生已完成的回答。

### 這次評測抓到的問題

評測不只產出數字，也實際找到幾個 bug，都已修正並補上測試：
- **Qdrant 的 RRF 同分結果順序不固定**：同一個查詢跑兩次，40 題中有 12 題排序不同，Recall@1 在兩次評測間跳動。改成多取幾筆、以（分數, chunk id）排序後再截斷。
- **gpt-oss 的引用格式五花八門**：`【S1】`、`【S2†L10-L15】`、`[\u200bS2]`（零寬空格）、`(S1)`。引用檢查原本只認 `[S1]`，57 個回答中有 13 個看起來完全沒有引用（`per_question.jsonl` 中標記 `citations_rechecked: true` 的列）：UI 不顯示來源，忠實度也被算成 0。現在這些寫法都會先正規化。已產生的回答用 `--recheck-citations` 重新套用檢查：檢索是確定性的，所以不呼叫 LLM 就能還原模型當時看到的來源，程式也會逐題驗證還原結果和原本一致。
- **免費額度用完時整個評測中斷**：429 錯誤沒有包成 `LLMError`。現在會乾淨地停下並存檔，`--resume` 只補沒做完的部分。

### 免費跑回答評測：Groq

```bash
# .env（key 只放在 .env，不進 repo）
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<你的 Groq key>
LLM_MODEL=openai/gpt-oss-120b
LLM_EFFORT=low
LLM_MAX_TOKENS=2000
```

judge 預設是 `qwen/qwen3.8-27b`（`--judge-model` 可改），刻意和生成模型不同家族。免費額度限制 judge 每分鐘只能輸出 1000 token，所以 judge 關閉推理（`--judge-effort none`）、輸出上限 900 token（[D22](docs/decisions.md)）。

## 開發

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

`uv run pytest` 預設全部離線執行，不需要任何 API key：
- 三家 LLM 供應商用 mock HTTP transport 驗證實際送出與解析的 wire format。
- RAG 測試用程式產生的合成 PDF、in-memory Qdrant 和 hashing embedding。

另有兩組標記測試，CI 也會跑：
- `uv run pytest -m integration`：連線真的 Postgres 與 Qdrant（需先 `docker compose up -d postgres qdrant`）。
- `uv run pytest -m models`：下載真實的 bge-small 與 cross-encoder 模型。

設計決策與出處見 [docs/decisions.md](docs/decisions.md)。
