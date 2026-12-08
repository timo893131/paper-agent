# 面試筆記

準備面試用。每個數字都標了來源檔，追問時可以直接打開。設計理由的完整版在 [decisions.md](decisions.md)（以下用 D 編號引用）。

## 1. 30 秒介紹

一個專門回答 arXiv 論文問題的 RAG 與 Agent 系統。重點不是「能回答」，而是三件事：
1. **每句話都能查證**：回答引用到論文與頁碼，證據不足就拒答。
2. **每個設計選擇都有數字**：自己建了 97 題的評測集，檢索、回答、微調、Agent 都用同一套程式量測，附信賴區間。
3. **可以換模型、可以看見每一步**：OpenAI、Anthropic、Ollama、任何 OpenAI 相容服務都能切換。每次問答和 Agent 執行都存成 trace，包含延遲、token、成本與被限流的重試。

## 2. 架構（白板版）

```
PDF（arXiv，鎖定版本）→ 逐頁解析 → 切塊（section / 256 / 512 token）
   → Qdrant：dense（bge-small）+ sparse（BM25）同一個 collection
問題 → BM25 與 dense 各取 50 → RRF 融合 → cross-encoder 重排取 8
   → 最高分低於門檻：直接拒答（不呼叫 LLM）
   → 否則 LLM 依 [S1] 編號作答 → 檢查引用 → SSE 串流回 UI
Agent：模型自己決定呼叫 list_papers / search_papers / search_arxiv / ingest_paper，
   有步數、工具次數、token 三種預算；最後一步不給工具，一定會結束
每次請求 → Postgres query_log（trace）→ Traces 頁
```

服務：FastAPI（API）、Streamlit（UI）、Qdrant、Postgres，用 docker compose 啟動。CI 跑 ruff、單元測試、integration 測試（真的 Postgres 與 Qdrant），並啟動整個 compose 做 smoke test。

## 3. 重要數字（都來自結果檔）

| 主題 | 數字 | 來源 |
| --- | --- | --- |
| 檢索：section 切塊 hybrid+rerank | Recall@10 0.813、MRR@10 0.531（82 題有解題） | `results/retrieval/20261206-151308-f5cb572/metrics.json` |
| 檢索：只用 dense | Recall@10 0.628、MRR@10 0.362 | 同上 |
| rerank 的代價 | p50 1647 ms，hybrid 只要 20 ms（4 核 CPU） | 同上 |
| 拒答門檻（test 半數） | 無解題正確拒答 0.857、有解題誤拒 0.171 | 同上，`refusal` |
| 回答：有回答時的正確率 | 0.841（judge，n=63） | `results/answer/20261206-152257-0d2eccb/metrics.json` |
| 回答：忠實度 | 0.976（judge，n=63） | 同上 |
| 回答：無解題 | 15 題全部拒答 | 同上 |
| 回答：跨篇比較題 | 10 題中 6 題被拒答，端到端只答對 1 題 | 同上 |
| 微調：dense MRR@10 | 0.362 → 0.398，差值 95% 區間 −0.032 到 +0.101（不顯著） | `results/finetune/20261207-054133-3564c9a-finetuned/compare_vs_base.json` |
| 微調：加 reranker 後 | 0.531 → 0.531（完全相同） | 同上 |
| Agent：比較題 test 5 題 | 一般 RAG 0 題正確、3 題拒答；Agent 2 題正確、1 題拒答 | `results/answer/20261207-071957-5630294-agent/per_question.jsonl` 與階段 3 的 `per_question.jsonl` |
| Agent 的代價 | 每題 4.7k–19k 輸入 token、30–89 秒 | 同上 |

**還沒量的（未測）**：Agent 在單篇題與無解題上的表現；dev 題 q081；D44 修改後的 Agent 表現；人工校驗 judge；HTTP 重試在評測中佔了多少延遲（D41 之後才開始記錄，評測還沒重跑）。

## 4. 可能被問的問題

### RAG 與檢索

**Q：為什麼用混合檢索，不只用向量？**
在 82 題有解題上，只用 dense 的 MRR@10 是 0.362，只用 BM25 是 0.444，混合是 0.469（section 切塊）。論文問題常有專有名詞和數字（模型名、資料集名），BM25 對這類詞比較準。混合只多約 20 ms。但三者的信賴區間有重疊，我會說「方向一致」，不會說「顯著較好」。

**Q：reranker 值得嗎？**
section 切塊上，Recall@10 從 0.732 到 0.813，但 p50 延遲從約 20 ms 變成約 1.6 秒，是整條檢索最慢的一段。固定長度切塊上效果好壞參半。我的假設是 cross-encoder 最多讀 512 token，長 chunk 被截斷。這個假設我沒有驗證，面試時會直接說是假設。

**Q：為什麼預設 section 切塊？**
fixed512 + rerank 的 Recall@10 其實最高（0.860），但和 section（0.813）的差距在信賴區間內。section 的 chunk 不跨章節，引用時顯示的章節名稱一定正確，對「可查證」這個目標比較重要。

**Q：拒答怎麼做？門檻怎麼定？**
兩層。第一層在檢索：reranker 最高分低於門檻就拒答，不呼叫 LLM。門檻在 dev 半數題目上選，在 test 半數上回報，避免用同一批題目調參又評分。第二層在模型：prompt 要求證據不足時只回 `INSUFFICIENT_EVIDENCE`。串流時會先暫存開頭，確定不是這個字串才開始送出，使用者不會看到半個 sentinel。代價是誤拒：有解題約 17–23% 被拒答。

**Q：引用怎麼確保是真的？**
段落編號 S1..S8 由程式指定，模型只能引用編號。回答後檢查每個編號是否存在，不存在的會移除並記錄。實測 gpt-oss 會寫出 `【S1】`、`【S2†L10-L15】`、帶零寬空格的 `[​S2]` 等變體。一開始 57 個回答中有 13 個因此「看起來沒有引用」。現在會先正規化（D25）。

### 評測

**Q：評測集怎麼來的？可信嗎？**
25 篇鎖定版本、記錄 SHA256 的論文，97 題：單篇 72、跨篇比較 10、無解 15。題目由 LLM 撰寫。每題附「論文、頁碼、原文 quote」，程式會自動檢查 quote 確實在那一頁（`paperrag eval validate`，CI 也會跑）。**人工抽查還沒做完**，這是目前最大的弱點，我會主動講。

**Q：gold 標註跟切塊方式綁在一起嗎？**
沒有。quote 會定位到全文的字元區間，chunk 涵蓋 quote 一半以上就算相關。所以同一份題目能公平比較三種切塊（D19）。

**Q：為什麼要信賴區間？**
題目不到 100 題，很多差距在 0.03 左右，不附區間很容易過度解讀。微調那段就是例子：MRR 進步 0.035，但區間包含 0。

**Q：LLM judge 可靠嗎？**
judge 刻意用和生成模型不同家族的模型（qwen 對 gpt-oss），另外搭配不靠 LLM 的規則指標：引用精確率、證據召回率。我抓到過 judge 誤判：q077 的引用段落明明寫了「170 倍」，judge 卻說沒有根據。judge 的判定還沒有人工校驗，所以 README 都會標註。

**Q：評測抓到什麼 bug？**
三個，都補了測試：
1. Qdrant RRF 同分時排序不固定，同一查詢跑兩次，40 題中 12 題排序不同。改成以（分數, chunk id）排序（D24）。
2. 引用格式的變體（見上）。
3. 免費額度的 429 沒有包成我們自己的錯誤型別，導致整個評測中斷。現在會存檔，並能用 `--resume` 接續。

### 微調

**Q：微調有用嗎？**
老實說，對最終系統沒有可量測的改善。dense 單獨使用時 MRR@10 從 0.362 到 0.398，但不顯著。加上 reranker 後指標完全一樣：相關段落原本就在前 50 名候選內，reranker 給的排序也相同。在 val（15 篇沒看過的論文、合成問題）上 MRR@10 從 0.577 到 0.615（`results/finetune/train-3564c9a/train_summary.json`）。差距的可能原因：val 和訓練資料是同一種合成問題，test 是另外撰寫的問題，風格不同。微調真正有價值的情境，是不用 reranker、要求低延遲的時候。

**Q：怎麼避免資料洩漏？**
依論文切分：test 就是 25 篇評測論文，train 120 篇、val 15 篇另外從 arXiv 搜尋，CI 檢查三組沒有交集。合成問題也會過濾掉和評測題太像的（Jaccard ≥ 0.5）（D26、D28）。

**Q：訓練的工程問題？**
在 Kaggle T4 上 batch 64 的 MNRL 會 OOM。改用 GradCache 版（CachedMultipleNegativesRankingLoss），保留 batch 64 的 in-batch negatives，同時把記憶體壓下來。hard negative 用「低於正例分數 95%」的規則，避免把其實也正確的段落當成負例（D29）。

### Agent

**Q：為什麼不用 LangGraph？**
需要的只是「呼叫工具、執行、回傳結果」的迴圈加上預算，核心迴圈 `agent/loop.py` 約 260 行（不含註解與空行）。自己寫才能做到：換供應商、每一步存進 trace、用腳本化的假模型做確定性測試（D35）。

**Q：怎麼避免 Agent 跑不停？**
三種預算：模型呼叫次數、工具呼叫次數、總 token。用完時最後一次呼叫不提供工具，所以一定以答案或拒答結束。模型偶爾產生格式壞掉的工具呼叫（Groq 回 400），會重試一次。

**Q：Agent 比一般 RAG 好多少？**
只在比較題上量過。test 5 題：一般 RAG 0 題正確、3 題拒答；Agent 2 題正確、1 題拒答。但 5 題的信賴區間是 0 到 1，只能說方向一致。而且不是每題都變好：q076 一般 RAG 答出部分，Agent 反而拒答。代價是每題多用數倍 token，延遲 30–89 秒。我的結論是用路由：比較題才用 Agent。

**Q：trace 實際幫你找到什麼問題？**
一次 demo 執行中，模型把 DPR 的 arXiv id 記錯（2004.08909，正確是 2004.04906）。搜尋一個沒有索引的 id 時，工具原本靜靜地回傳 0 筆，模型就換說法又搜了三次，把預算用完。在 Traces 頁上一眼就看得出來：三個「0 passages」的步驟。現在工具會直接回錯誤，指出哪些 id 沒有索引，並提示先用 `list_papers` 查。修完再跑一次，又看到下一個問題：錯誤訊息和 system prompt 都提到 `ingest_paper`，但那次執行沒有開放這個工具，模型照樣去呼叫，被 Groq 以 400 拒絕兩次。所以現在只提這次執行真的有的工具（D44）。教訓是：工具的錯誤訊息也是 prompt 的一部分。這個修改發生在 Agent 評測之後，對評測結果的影響未測。同一天的 query log 也顯示限流有多常見：最近 10 次 Agent 執行中有 8 次被限流（`docs/screenshots/traces-log.png`；query log 在本機 Postgres，沒有進 repo）。

**Q：怎麼避免調 prompt 時作弊？**
沿用階段 3 的 dev/test 切分。只看 dev 的 5 題調 prompt，test 的 5 題在 prompt 定案後只跑一次（D39）。

### 工程與可觀測性

**Q：怎麼支援多家 LLM？**
自己定義中性型別（Message、ToolSpec、ToolCall、LLMResponse），每家寫一個轉接層。難點在 tool calling 格式不同：OpenAI 是兩種 item、Anthropic 是 block 而且同一輪結果要合併、Ollama 沒有 call id。reasoning 模型的中間狀態要原樣送回（D1、D2）。測試用 mock HTTP transport，檢查真正送出去的 JSON。

**Q：怎麼知道慢在哪？**
每個請求都存成 trace，記錄檢索、每次 LLM 呼叫、每次工具呼叫的延遲。階段 3 發現 LLM 呼叫 p50 約 20 秒，但最快的不到 1 秒，懷疑是免費額度的 429 重試。所以階段 6 在 HTTP client 掛 hook，記錄每次呼叫實際送了幾次請求、等了多久（D41）。這個懷疑**還沒用重跑評測證實**。

**Q：成本怎麼算？**
`pricing.yaml` 記錄每個模型的價格與來源網址。沒有價格的模型（例如 Groq 免費額度）顯示「未定價」，不估算；只要有一次呼叫沒有價格，總和就顯示未知，避免看起來精確的部分總和。

**Q：為什麼 Traces 存 Postgres，不用 Langfuse？**
少一個服務，而且 trace 格式完全自己掌握。需要跨 run 查詢（篩選、統計），所以放 Postgres；評測附帶的 trace 則用檔案，跟著結果一起 commit（D37、D40）。要接 Langfuse 或 OpenTelemetry，可以把 `TraceStore` 換一個實作，但**目前沒有做**。

## 5. 限制與下一步（主動講）

- 評測題由 LLM 撰寫，人工抽查還沒完成；judge 沒有人工校驗。
- 跨篇比較題只有 10 題。Agent 跑了這 10 題，但 dev 的 q081 沒有跑完（碰到每日 token 上限）。
- Agent 在單篇題與無解題上未測；比較好的做法可能是依問題類型路由。
- reranker 截斷長 chunk 的假設沒有驗證。
- 免費額度造成延遲數字不代表模型本身的速度。
- 用真實模型跑過的只有 Groq（OpenAI 相容 provider）。OpenAI、Anthropic、Ollama 的轉接層只用 mock HTTP 驗證送出與解析的格式，沒有用真實 key 或模型跑過（D7）。

## 6. 兩分鐘 demo 腳本

事前準備（不算在兩分鐘內）：`.env` 設好真實 LLM（例如 Groq）與 `REFUSAL_MIN_SCORE=3.6887`；`docker compose up` 後在 Papers 頁加入要示範的論文（至少 DPR `2004.04906v3` 與 Contriever `2112.09118v4`；兩篇都拿 BM25 當基準）。預設的 fake provider 只會摘錄段落，Agent 示範需要真實模型。

1. 打開 http://localhost:8501。
2. **Ask**：問一個單篇問題，例如 DPR 的訓練 batch size。指出串流、引用到頁碼、展開來源原文、caption 裡的延遲與 token。
3. 問一個語料裡沒有的問題，展示檢索層拒答（不花 LLM token）。
4. **Agent**：問比較題，例如 DPR 與 Contriever 和 BM25 的比較。指出每一步即時出現，以及最後的引用。
5. **Traces**：點進剛剛的 Agent 執行，看每一步的延遲占比與 token；上方是最近查詢的 p50/p95 與被限流的次數。
6. **Evaluation**：檢索表格與信賴區間；Agent 對一般 RAG 的逐題比較；微調「不顯著」那張表。強調每張表都標了來源檔。
