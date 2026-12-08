# paperrag

[![ci](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/timo893131/paper-agent/actions/workflows/ci.yml)

**問論文問題，得到可查證的答案。** 一個專注研究論文的 RAG 與 Agent 系統：每句話都引用到論文與頁碼，證據不足就拒答；每個設計選擇都用可重跑的評測量過，並附信賴區間。

![Ask 頁：回答引用到論文與頁碼，下方是延遲、token 與 trace 連結](docs/screenshots/ask.png)

## 特色

- **可查證**：混合檢索（BM25 + dense）加 cross-encoder 重排，模型只能引用程式編號的段落，回答後逐一檢查引用。檢索分數低於校準過的門檻時，不呼叫 LLM 直接拒答。
- **用數字做決定**：25 篇鎖定版本的論文、97 題評測集（含 15 題無解題）。切塊、檢索、拒答門檻、embedding 微調、Agent 都用同一套程式量測，結果檔全部進 repo。
- **多步驟 Agent**：跨篇比較題交給 Agent。它會先查有哪些論文、再逐篇搜尋，有步數與 token 預算，一定會結束。
- **看得見每一步**：每個問題和每次 Agent 執行都存成 trace，包含各步驟延遲、token、成本，以及被 API 限流而重試的次數與等待時間。
- **換模型只改設定**：OpenAI、Anthropic、Ollama、任何 OpenAI 相容服務（例如 Groq 免費額度），tool calling 都經過同一層中性介面。實際用真實模型跑過的是 Groq（OpenAI 相容）；OpenAI、Anthropic、Ollama 用 mock HTTP 驗證送出與解析的格式，沒有用真實 key 跑過。

## 結果摘要

每個數字都來自 repo 裡的結果檔，詳細表格與信賴區間在下方各節。

| 問題 | 結果 | 來源 |
| --- | --- | --- |
| 混合檢索 + 重排找得到證據嗎？ | Recall@10 0.813、MRR@10 0.531（82 題有解題，section 切塊）；只用 dense 是 0.628／0.362 | [retrieval metrics](results/retrieval/20261206-151308-f5cb572/metrics.json) |
| 有回答時答得對嗎？ | judge 判正確 0.841、忠實度 0.976（n=63）；無解題 15 題全部拒答 | [answer metrics](results/answer/20261206-152257-0d2eccb/metrics.json) |
| 代價是什麼？ | 有解題 82 題中 19 題被誤拒；跨篇比較題 10 題只答對 1 題 | 同上 |
| Agent 能救比較題嗎？ | test 5 題：正確 0 → 2、拒答 3 → 1；但每題 4.7k–19k 輸入 token、30–89 秒，5 題不足以宣稱顯著 | [agent per_question](results/answer/20261207-071957-5630294-agent/per_question.jsonl) |
| 微調 embedding 有用嗎？ | dense MRR@10 0.362 → 0.398，但差值 95% 區間 −0.032 到 +0.101，不顯著；加上 reranker 後完全沒有差別 | [compare_vs_base.json](results/finetune/20261207-054133-3564c9a-finetuned/compare_vs_base.json) |

**未測**：Agent 在單篇題與無解題上的表現、人工校驗 judge、評測題的人工抽查（尚未完成）。

## 架構

```mermaid
flowchart LR
  UI[Streamlit UI] -->|HTTP / SSE| API[FastAPI]
  API --> RET[混合檢索<br/>BM25 + bge-small, RRF]
  RET --> QD[(Qdrant)]
  RET --> RR[cross-encoder 重排]
  RR -->|分數低於門檻| REF[拒答]
  RR --> LLM[LLM provider<br/>OpenAI / Anthropic / Ollama / 相容服務]
  API --> AG[Agent loop<br/>list / search / arXiv / ingest]
  AG --> RET
  AG --> LLM
  API --> PG[(Postgres<br/>論文目錄、query log)]
  UI -.->|讀取| RES[results/ 評測結果檔]
```

## 介面

| 頁面 | 用途 |
| --- | --- |
| **Ask** | 一般 RAG：串流回答、引用到頁碼、檢索到的段落與分數、延遲與 token |
| **Agent** | 多步驟研究：每一步（模型決定呼叫什麼工具、工具結果）即時出現 |
| **Papers** | 輸入 arXiv id 下載並建立索引 |
| **Retrieval** | 同一個查詢在 BM25、dense、hybrid、hybrid + rerank 的排序並排比較（不呼叫 LLM） |
| **Traces** | 每個問題與 Agent 執行的步驟時間軸；最近查詢的 p50/p95 延遲、token、被限流次數 |
| **Evaluation** | 檢索、回答品質、Agent 對一般 RAG、微調的結果表，每張表標示來源檔；不需要 API 也能看 |

<table>
<tr>
<td><img src="docs/screenshots/traces.png" alt="Traces：一次 Agent 執行的每一步"><br>Traces：評測中一次 Agent 執行（q080）的每一步、延遲占比、引用</td>
<td><img src="docs/screenshots/traces-log.png" alt="Traces：query log"><br>Traces：query log 的統計，包含被限流的次數</td>
</tr>
<tr>
<td><img src="docs/screenshots/evaluation-agent.png" alt="Evaluation：Agent 對一般 RAG"><br>Evaluation：Agent 對一般 RAG 的逐題比較</td>
<td><img src="docs/screenshots/evaluation-retrieval.png" alt="Evaluation：檢索"><br>Evaluation：檢索指標與信賴區間</td>
</tr>
</table>

截圖是實際執行的畫面，畫面中的單次回答不是評測結果。哪張用了哪個模型、Agent 頁為什麼是一次拒答（[agent.png](docs/screenshots/agent.png)），見 [docs/screenshots/README.md](docs/screenshots/README.md)。

## Quick start

```bash
cp .env.example .env   # 不填任何 key 也能啟動：預設 LLM_PROVIDER=fake
docker compose up --build
```

- API：http://localhost:8000/docs
- UI：http://localhost:8501
- 換成真實模型：在 `.env` 設定 `LLM_PROVIDER=openai`、`anthropic`、`ollama` 或 `openai_compatible`（例如免費的 Groq，設定見[評測](#免費跑回答評測groq)），並填入對應的 key。
- 檢索層拒答：在 `.env` 設定 `REFUSAL_MIN_SCORE=3.6887`（在評測集上校準的值，見[檢索](#檢索)）；不設定時只靠模型自己判斷證據不足。
- 本機 Ollama：`docker compose --profile ollama up`，之後執行 `docker compose exec ollama ollama pull llama3.2`。

加入論文並提問（UI 的 Papers / Ask 分頁也可以操作）：

```bash
curl -X POST localhost:8000/v1/papers -H 'content-type: application/json' \
  -d '{"arxiv_ids": ["2005.11401v4", "2004.04906v3"]}'
curl -N -X POST localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How many retrieved documents does RAG-Token use for open-domain QA?"}'
```

`/v1/ask` 串流事件依序為 `retrieval`（檢索到的段落、分數、各階段耗時）→ `token` → `citations`（論文、頁碼、章節、原文）→ `done`（延遲、token、成本、HTTP 重試、query log 的 `run_id`）。證據不足時改送 `refusal`。第一次啟動會下載 embedding 與 reranker 模型（約 130 MB），`/health/ready` 的 `models` 欄位變成 `ok` 就代表可以使用。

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
uv run paperrag eval retrieval     # 3 種切塊 × 4 種檢索（rerank 在 CPU 上較慢）
uv run paperrag eval answer        # 需要 LLM（見下方 Groq 設定）；免費額度每天 200k token 不夠一次跑完 97 題，用 --resume 接續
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
- **只用 dense 在三種切塊下都最差**。bge-small 未經領域微調；階段 4 微調後 section 的 dense MRR@10 從 0.362 到 0.398，但不顯著（見 [Embedding 微調](#embedding-微調)）。
- **混合檢索在三種切塊下的 Recall@5 與 MRR 都高於單獨的 BM25 或 dense**，延遲只多約 20 ms。
- **reranker 對 section 切塊幫助最明顯**（Recall@10 0.732 → 0.813），對固定長度切塊則好壞參半：fixed512 的 Recall@10 最高（0.860），但 Recall@1 下降。一個**未驗證的假設**：這個 cross-encoder 最多讀 512 個 token（已確認 `max_length=512`），問題加上 512 token 的 chunk 會被截斷。
- **reranker 是延遲的主要來源**：在 4 核 CPU 上重排 50 個候選，p50 約 1–2 秒。
- 預設維持 `section` + hybrid + rerank：它和 fixed512 + rerank 的差距在信賴區間內，而 section 的 chunk 不跨章節，引用時顯示的章節名稱一定正確。

### 回答品質

設定：`section` 切塊、hybrid + rerank、前 8 個 chunk 給 LLM、檢索層拒答門檻取自上面的校準。生成與評分都用 Groq 免費額度；因每日額度用完，等額度回補後分四次接續跑完（每次接續的 commit 與動作記在 `config.json` 的 `resumes`）。

來源：[`results/answer/20261206-152257-0d2eccb/metrics.json`](results/answer/20261206-152257-0d2eccb/metrics.json)（commit `0d2eccb`；生成 `openai/gpt-oss-120b`，judge `qwen/qwen3.8-27b`（reasoning none，輸出上限 900）；拒答門檻 3.6887）

| 指標 | 全部 | 單篇 | 跨篇比較 |
| --- | --- | --- | --- |
| 有解題誤拒率 | 0.232 (0.15–0.33, n=82) | 0.181 (0.10–0.28, n=72) | 0.600 (0.30–0.90, n=10) |
| 正確（judge） | 0.841 (0.75–0.92, n=63) | 0.881 (0.80–0.95, n=59) | 0.250 (0.00–0.75, n=4) |
| 正確或部分正確（judge） | 0.984 (0.95–1.00, n=63) | 0.983 (0.95–1.00, n=59) | 1.000 (1.00–1.00, n=4) |
| 忠實度：陳述被其引用來源支持的比例（judge） | 0.976 (0.95–0.99, n=63) | 0.974 (0.95–0.99, n=59) | 1.000 (1.00–1.00, n=4) |
| 引用精確率：引用落在 gold 證據的比例（規則） | 0.515 (0.42–0.61, n=63) | 0.538 (0.44–0.63, n=59) | 0.175 (0.00–0.38, n=4) |
| 證據召回率：gold 證據被引用涵蓋的比例（規則） | 0.735 (0.62–0.83, n=63) | 0.771 (0.66–0.86, n=59) | 0.208 (0.00–0.42, n=4) |
| 含無效引用的回答比例（規則） | 0.000 (0.00–0.00, n=63) | 0.000 (0.00–0.00, n=59) | 0.000 (0.00–0.00, n=4) |
| 端到端：有解題答對比例（拒答算錯） | 0.646 (0.54–0.74, n=82) | 0.722 (0.61–0.82, n=72) | 0.100 (0.00–0.30, n=10) |

無解題正確拒答率：1.000 (1.00–1.00, n=15)；拒答原因：{"low_retrieval_score": 29, "model_insufficient_evidence": 5}

| 延遲（p50／p95）與用量 | 數值 |
| --- | --- |
| 檢索（embedding + 搜尋 + rerank）（n=97） | 1633 ms／1918 ms |
| 檢索層拒答，端到端（不呼叫 LLM）（n=29） | 1619 ms／1919 ms |
| 有回答：首 token（n=63） | 21450 ms／29538 ms |
| 有回答：LLM 呼叫（n=63） | 19937 ms／27862 ms |
| 有回答：端到端（n=63） | 21610 ms／29644 ms |
| 生成 token（68 次呼叫） | 輸入 195,773／輸出 10,342；成本 未定價（免費額度，pricing.yaml 無此模型） |
| judge token（63 次呼叫） | 輸入 65,993／輸出 17,111；成本 未定價（免費額度，pricing.yaml 無此模型） |

觀察：
- **無解題 15 題全部拒答**：14 題在檢索層就拒答（不花 LLM token），1 題由模型回 `INSUFFICIENT_EVIDENCE`。
- **代價是誤拒**：有解題 82 題中有 19 題被拒答。單篇題的誤拒率 0.181，和檢索評測在 test 半數預估的 0.171 接近。
- **單篇題**：有回答時 judge 判正確 0.881，忠實度 0.974；把拒答也算錯的端到端正確率是 0.722。
- **跨篇比較題是明顯弱點**：10 題中 6 題被拒答（4 題是模型自己判斷證據不足），端到端只答對 1 題。有回答的 4 題，gold 證據被引用涵蓋的比例只有 0.208。一次檢索取前 8 個 chunk，很難同時涵蓋兩篇論文。這正是階段 5 Agent 要解決的問題：拆成子問題，逐篇檢索。
- **引用精確率（0.515）遠低於忠實度（0.976）**：引用的 chunk 常常不是標註的 gold 段落，但 judge 認為它們確實支持陳述，因為同一事實常在論文中出現多次。規則指標只是下限。**judge 的判定尚未經人工校驗**。
- **延遲不代表模型速度**：有回答的請求中，首 token 到結束只差約 0.2 秒，時間幾乎都花在 LLM 呼叫。最快的幾次呼叫不到 1 秒（例如 q002 的 LLM 呼叫 614 ms，見 `per_question.jsonl`），p50 卻約 20 秒。推測主要是免費額度每分鐘 8000 token 限制下，SDK 自動重試 429 的等待時間，但結果檔沒有記錄重試次數，無法分開。階段 6 起每次呼叫都會記錄 HTTP 重試（見[可觀測性](#可觀測性)），但這次評測是在那之前跑的，**重試佔了多少延遲仍是未測**。
- **成本**：免費額度，`pricing.yaml` 沒有這兩個模型的價格，所以標示未定價，不估算。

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

## Embedding 微調

在免費 T4 GPU 上微調 `BAAI/bge-small-en-v1.5`，再用和[評測](#評測)**同一份檢索評測程式**、同樣 25 篇論文與 97 題比較。可以在 Kaggle（`kgrun.toml`）或 Colab（[notebooks/finetune_bge_small.ipynb](notebooks/finetune_bge_small.ipynb)）跑，兩者都不需要 LLM API key。

結果（Kaggle T4；訓練資料在 commit `c003d33` 產生，訓練與評測在 `3564c9a`，兩者之間只改了訓練的記憶體用法；section 切塊，82 題有解題）。來源：原始 [`results/finetune/20261207-053832-3564c9a-base/metrics.json`](results/finetune/20261207-053832-3564c9a-base/metrics.json)、微調 [`results/finetune/20261207-054133-3564c9a-finetuned/metrics.json`](results/finetune/20261207-054133-3564c9a-finetuned/metrics.json)、成對比較 [`compare_vs_base.json`](results/finetune/20261207-054133-3564c9a-finetuned/compare_vs_base.json)：

| 檢索 | 模型 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 原始 bge-small | 0.213 | 0.508 | 0.628 | 0.362 | 0.422 |
| dense | 微調後 | 0.240 | 0.541 | 0.679 | 0.398 | 0.452 |
| hybrid（BM25 + dense） | 原始 | 0.303 | 0.646 | 0.732 | 0.469 | 0.524 |
| hybrid（BM25 + dense） | 微調後 | 0.345 | 0.644 | 0.734 | 0.493 | 0.539 |
| hybrid + reranker | 原始 | 0.339 | 0.720 | 0.813 | 0.531 | 0.588 |
| hybrid + reranker | 微調後 | 0.339 | 0.720 | 0.813 | 0.531 | 0.588 |

怎麼讀這些數字：
- **dense 的 MRR@10 從 0.362 到 0.398（+0.035），但在 82 題上不顯著**：成對 bootstrap 的差值 95% 區間是 −0.032 到 +0.101，包含 0。29 題變好、15 題變差。另外兩種切塊的 dense 也是同方向、同樣不顯著（fixed512 +0.037，fixed256 +0.007）。
- **在 val（15 篇沒看過的論文、231 題合成問題）上有改善**：MRR@10 從 0.577 到 0.615，三個 epoch 依序 0.593、0.608、0.615（[`train_summary.json`](results/finetune/train-3564c9a/train_summary.json)）。val 和訓練資料是同一種由 Qwen2.5-1.5B 產生的問題；test 的 97 題是另外撰寫的研究者式問題（[D20](docs/decisions.md)；同樣由 LLM 撰寫，人工抽查尚未完成），風格不同，增幅較小、較不確定並不意外。
- **加上 reranker 後完全沒有差別**：reranker 從混合檢索的前 50 名重新排序。微調改變了部分題目前 50 名裡的候選（`per_question.jsonl` 中 261 列有 69 列排序不同），但相關段落都仍在前 50 名內、reranker 給的名次也相同，所以指標一樣。對這個系統的最終檢索品質來說，**微調沒有帶來可量測的改善**；它的價值在不用 reranker、需要低延遲的情境（dense p50 約 12 ms，加 reranker 約 280 ms，見 metrics.json）。
- **可重現性**：Kaggle 上用原始模型跑出的 12 組設定中，11 組和階段 3 在 Qdrant 伺服器上的結果完全相同，只有 fixed256/hybrid 差 0.012（GPU 與 CPU 的浮點差異造成 RRF 同分順序不同）。
- **成本**：產生資料 18 分鐘、訓練加評測 12 分鐘，訓練本身 176 秒（[`kgrun_stage_*.json`](results/finetune/train-3564c9a/)，`train_summary.json` 的 train_runtime）。都在 Kaggle 免費額度內。
- **模型下載**：微調後的權重在 Hugging Face：[`timo893131/bge-small-en-v1.5-paperrag`](https://huggingface.co/timo893131/bge-small-en-v1.5-paperrag)。系統預設仍用原始模型（理由見上）；要試微調版，設 `EMBEDDING_MODEL=timo893131/bge-small-en-v1.5-paperrag`，再用 `paperrag ingest --force <arXiv id>` 重建索引（向量存在以模型命名的另一個 collection，不會和原始模型混用；不加 `--force` 會因為論文已在目錄中而跳過）。

流程（每一步的理由見 [D26–D32](docs/decisions.md)）：
1. **依論文切分**（`paperrag ft split`）：test 就是 25 篇評測論文；train 120 篇、val 15 篇另外從 arXiv 搜尋（cs.CL / cs.IR、2019 年後、排除 survey）。清單鎖在 [`evals/finetune_split.yaml`](evals/finetune_split.yaml)，CI 檢查三組沒有交集。
2. **合成問題**（`ft data`）：每篇取 20 個段落，用 Qwen2.5-1.5B-Instruct（greedy）各產生一個問題，再過濾掉指涉段落、抄原文、引用編號、和評測題太像（Jaccard ≥ 0.5）的問題。
3. **hard negative**：用原始模型在其他論文的段落中找最像的一個，但分數要低於正例的 95%，避免把其實也正確的段落當成負例。
4. **訓練**（`ft train`）：MultipleNegativesRankingLoss（GradCache 版，T4 放得下 batch 64）、batch 64、3 epoch，依 val 的 MRR@10 選最佳 epoch；如果微調反而變差，程式會直接說。
5. **評測**（`ft evaluate --memory`）：用嵌入式 Qdrant，不需要 Docker。本機用原始模型驗證過，嵌入式後端和 Qdrant 伺服器跑出的指標完全相同。

在 Kaggle 免費 T4 上跑（用 [kaggle-gpu-runner](https://github.com/timo893131/kaggle-gpu-runner)，設定在 [`kgrun.toml`](kgrun.toml)，分成 `data`、`train` 兩個階段；Kaggle 要能 clone，所以 repo 必須是 public）：

```bash
export KAGGLE_USERNAME=<你的 Kaggle 帳號>   # token 放在 ~/.kaggle 或環境變數，不進 repo
kgrun push data && kgrun watch data --requeue-after 30
kgrun push train && kgrun watch train --requeue-after 30
kgrun output train -o out/kaggle --exclude "state/finetune/passages_*" "state/finetune/raw_*"
```

或在本機逐步執行：

```bash
uv sync --extra finetune
uv run paperrag ft split
uv run paperrag ft data --generator local      # 或 --generator llm：用 .env 設定的 LLM
uv run paperrag ft train
uv run paperrag ft evaluate --model base --label base --memory
uv run paperrag ft evaluate --model data/finetune/run/model --label finetuned --memory
```

## 多步驟 Agent

一般 RAG 一次檢索 8 段就作答，跨篇比較題很難同時找到每篇論文的證據（[回答品質](#回答品質)）。Agent 讓模型自己決定下一步：先查索引裡有哪些論文，再逐篇搜尋，證據夠了才作答。

```bash
uv run paperrag agent "How do RAG, REALM and GraphRAG differ in the size of the text chunks they index?"
```

每一步（模型要呼叫的工具、工具結果、延遲）會即時印出，最後印出答案、引用與 trace 檔路徑。

- **工具**：`list_papers`、`search_papers`（混合檢索 + rerank，可限定論文）、`search_arxiv`、`ingest_paper`（下載並建索引，每次最多 3 篇，可關閉）。
- **預算**：模型呼叫 8 次、工具呼叫 16 次、整次 60k token。用完時最後一次呼叫不提供工具，所以一定以「有引用的答案」或「拒答」結束。
- **引用**：搜到的段落整次執行統一編號 S1、S2……，最終答案用和一般 RAG 相同的引用檢查。
- **trace**：每次模型呼叫與工具呼叫的輸入、輸出、延遲、token、成本都存下來；`POST /v1/agent/runs` 以 SSE 即時送出每一步，`GET /v1/agent/runs/{id}` 讀回完整 trace。
- 設計理由見 [D35–D39](docs/decisions.md)；測試用腳本化的假模型，不需要網路。

### 比較題：Agent 對一般 RAG

同一個生成模型（Groq `openai/gpt-oss-120b`）、同一個 judge、同一套評分。prompt 只依 dev 題調整（[D39](docs/decisions.md)），以下是 prompt 定案後才第一次跑的 **test 5 題**。來源：Agent [`results/answer/20261207-071957-5630294-agent/per_question.jsonl`](results/answer/20261207-071957-5630294-agent/per_question.jsonl)（每題的 trace 在 `traces/`），一般 RAG [`results/answer/20261206-152257-0d2eccb/per_question.jsonl`](results/answer/20261206-152257-0d2eccb/per_question.jsonl)。

| 題目 | 一般 RAG（階段 3） | Agent | Agent 生成 token（輸入／輸出） | Agent 延遲 |
| --- | --- | --- | --- | --- |
| q074 | 拒答 | 部分正確 | 19,133／442 | 77 s |
| q076 | 部分正確 | 拒答 | 4,728／128 | 33 s |
| q078 | 拒答 | **正確** | 9,784／484 | 59 s |
| q080 | 部分正確 | **正確** | 11,376／479 | 30 s |
| q082 | 拒答 | 部分正確 | 11,398／413 | 89 s |

- **正確 0 → 2 題，拒答 3 → 1 題**。有回答的題目中，gold 證據被引用涵蓋的比例 0.583，忠實度 0.929（[`metrics.json`](results/answer/20261207-071957-5630294-agent/metrics.json)）。
- **不是每題都變好**：q076 一般 RAG 答出部分，Agent 搜了兩次後判斷證據不足而拒答。
- **只有 5 題**，信賴區間很寬（`metrics.json` 中正確率的 95% 區間是 0 到 1），只能說方向一致，不能說顯著。
- **代價**：Agent 每題平均約 11k 輸入 token、3–5 次模型呼叫（見各題 trace 的 totals），延遲 30–89 秒；一般 RAG 在這 5 題每次呼叫約 2–3k 輸入 token，延遲 2–23 秒。跨篇比較才值得用 Agent，單篇問題用一般 RAG 就好。
- **dev 5 題**（[`results/answer/20261207-071020-4138062-agent`](results/answer/20261207-071020-4138062-agent/per_question.jsonl)，調 prompt 用，不算成績）：2 題正確、2 題部分正確；q081 兩次都碰到 Groq 每日 token 上限而未完成，標為**未測**。一般 RAG 在這 5 題是 1 題正確。
- **Agent 在單篇題與無解題上的表現未測**：免費額度每天 20 萬 token，Agent 一題約 1–2 萬，97 題要跑好幾天。
- **之後改過的地方**：階段 6 讓 Agent 只跟模型提起這次執行有提供的工具，並在搜尋沒有索引的論文 id 時回錯誤（[D44](docs/decisions.md)）。上面的結果是修改前的 prompt 跑出來的，修改後**未重測**。
- **judge 會誤判**：dev 題 q077 中，judge 把「ColBERT 快 170 倍」判為沒有根據，但被引用的段落確實寫了 170。judge 的判定尚未經人工校驗。

## 可觀測性

API 收到的每個問題與每次 Agent 執行都存成一筆 trace，放在 Postgres 的 `query_log` 表（[D40](docs/decisions.md)）。一般 RAG 的 trace 有兩步：檢索與 LLM 呼叫；Agent 的 trace 有每一次模型呼叫與工具呼叫。每一步記錄：

- 輸入、輸出（段落只存編號、論文、分數）、延遲、token、成本（`pricing.yaml` 沒有價格的模型標示未定價，不估算）。
- LLM 呼叫背後的 HTTP 請求次數、429 與 5xx 次數，以及重試花掉的時間（[D41](docs/decisions.md)）。失敗的呼叫也會記錄，所以被限流到失敗時看得出等了多久。

```bash
curl 'localhost:8000/v1/traces?kind=agent&limit=20'  # 最近的執行（摘要）
curl localhost:8000/v1/traces/stats                  # 每種請求的狀態數、p50/p95、token、成本、被限流次數
curl localhost:8000/v1/traces/<run_id>               # 完整 trace
```

UI 的 Traces 頁顯示同樣的內容，也能打開評測結果附帶的 trace（`results/answer/<run>/traces/`）。沒有接 Langfuse 或 OpenTelemetry；要接的話，換一個 `TraceStore` 實作即可（未實作）。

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

## 文件

- [docs/decisions.md](docs/decisions.md)：每個設計決策、理由與出處（D1–D45）。
- [docs/interview-notes.md](docs/interview-notes.md)：面試筆記：架構白板版、重要數字與來源、常見追問、限制。
- [docs/PLAN.md](docs/PLAN.md)：原始計畫。
- [docs/eval-review.md](docs/eval-review.md)：評測題的自動檢查與人工抽查方法。

## 開發歷程

每個階段一個 PR：

| 階段 | 內容 | PR |
| --- | --- | --- |
| 1 | 骨架：LLM provider 介面（OpenAI / Anthropic / Ollama / Fake）、FastAPI 串流、docker compose、CI | [#3](https://github.com/timo893131/paper-agent/pull/3) |
| 2 | RAG：arXiv 下載、逐頁解析、3 種切塊、Qdrant 混合檢索、cross-encoder rerank、引用與拒答、SSE 問答 | [#4](https://github.com/timo893131/paper-agent/pull/4) |
| 3 | 評測：25 篇論文、97 題、檢索指標與信賴區間、拒答門檻校準、回答品質（規則 + LLM judge）、OpenAI 相容 provider | [#5](https://github.com/timo893131/paper-agent/pull/5) |
| 4 | embedding 微調：依論文切分、合成問題、hard negative、Kaggle T4 訓練、成對 bootstrap 比較 | [#6](https://github.com/timo893131/paper-agent/pull/6)、[#7](https://github.com/timo893131/paper-agent/pull/7) |
| 5 | 多步驟 Agent：tool calling、預算、trace、SSE、與一般 RAG 同一套評分 | [#8](https://github.com/timo893131/paper-agent/pull/8) |
| 6 | 可觀測性（query log、HTTP 重試）、六頁介面、README、面試筆記 | [#9](https://github.com/timo893131/paper-agent/pull/9) |
| 收尾 | 驗收：錯誤訊息遮掉帳號 id、README 連到 HF 上的微調模型 | [#10](https://github.com/timo893131/paper-agent/pull/10) |

2025 年的第一版保留在 [legacy/](legacy/)。
