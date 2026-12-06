# paperrag

[![ci](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml)

一個專注研究論文的 RAG 與 Agent 系統：混合檢索、引用到論文與頁碼、證據不足時拒答，並用可重跑的評測集與 embedding 微調量化每個設計選擇。

> **v2 開發中**。完整計畫見 [docs/PLAN.md](docs/PLAN.md)，各階段以獨立 PR 交付。2025 年的第一版保留在 [legacy/](legacy/)。

## 進度

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 1 | 骨架：LLM provider 介面（OpenAI / Anthropic / Ollama / Fake）、FastAPI 串流、docker compose、CI | 完成（PR #3） |
| 2 | RAG：arXiv 下載、逐頁解析、3 種切塊、Qdrant 混合檢索（BM25 + dense，RRF）、cross-encoder rerank、引用到論文與頁碼、兩層拒答、SSE 問答 | 本 PR |
| 3 | 評測集與評測指標 | 未開始 |
| 4 | embedding 微調（Colab） | 未開始 |
| 5 | 多步驟 Agent | 未開始 |
| 6 | 介面、README 產品頁、面試筆記 | 未開始 |

評測、微調、延遲的數字都還**未測**，會在對應階段以實際結果檔補上。

## Quick start

```bash
cp .env.example .env   # 不填任何 key 也能啟動：預設 LLM_PROVIDER=fake
docker compose up --build
```

- API：http://localhost:8000/docs
- UI：http://localhost:8501
- 換成真實模型：在 `.env` 設定 `LLM_PROVIDER=openai`、`anthropic` 或 `ollama`，並填入對應的 key。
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
