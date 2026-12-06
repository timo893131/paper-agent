# 設計決策紀錄

每一條記錄：做了什麼決定、為什麼、依據的來源。面試追問時以這份為準。

## 階段 1：骨架與 LLM 層

### D1. 自己寫 provider 介面，不用 LangChain／LiteLLM
- **決定**：`src/paperrag/llm/` 定義一組中性型別（`Message`、`ToolSpec`、`ToolCall`、`LLMResponse`、`Usage`）。OpenAI、Anthropic、Ollama、Fake 各自實作 `complete()`（可帶 tools）與 `stream()`。
- **理由**：
  - 三家的 tool calling 格式不同：OpenAI 用 `function_call` 和 `function_call_output` 兩種 item；Anthropic 用 `tool_use` 和 `tool_result` 兩種 block，而且同一輪的所有結果必須放在同一則 user 訊息；Ollama 的 tool call 沒有 id。統一這些差異，正是 Agent 能夠切換供應商的關鍵。
  - 自己實作可以用 mock HTTP transport 測試真正送出的 wire format（見 `tests/test_*_provider.py`），依賴也比較少。
- **取捨**：新增供應商要自己寫轉接層，約 150 行。

### D2. reasoning 模型的中間狀態原樣回傳
- **決定**：`Message.raw` 保存供應商原生的 assistant 輸出，回傳給同一個供應商時原樣送回。
- **理由**：
  - OpenAI reasoning 模型帶 tool call 時，reasoning items 必須連同 tool 結果一起送回（OpenAI function calling 指南）。
  - Claude 的 thinking block 也要原樣送回（Anthropic 文件，preserved thinking）。
  - 若只保留文字，多步驟 Agent 在第二步就可能出錯或失去推理脈絡。

### D3. OpenAI 用 Responses API，不用 Chat Completions
- **來源**：https://developers.openai.com/api/docs/models/gpt-6-luna （2026-12-05 讀取）。
- **理由**：該頁註明 Chat Completions 只有在 `reasoning_effort` 設為 `none` 時才支援 function calling；Responses API 在任何 effort 下都支援 tools。
- **做法**：以 `store=False` 無狀態呼叫，reasoning items 會帶 encrypted content，可在下一輪送回（OpenAI reasoning 指南）。

### D4. Anthropic：預設 `claude-opus-5-5`，並開啟 server-side refusal fallback
- 這個模型的 thinking 一律開啟，不接受 `temperature`，也不接受強制的 `tool_choice`。因此請求都不帶這些參數，深度用 `output_config.effort` 控制（`LLM_EFFORT`）。
- `fallbacks="default"`（beta `server-side-fallback-2026-07-01`）：模型因政策拒答時，API 會在同一次呼叫內改由伺服器定義的 fallback 模型回答；`LLMResponse.model` 記錄實際回答的模型。不支援 fallback 的模型會忽略這個設定。可用 `ANTHROPIC_FALLBACKS=false` 關閉。
- 仍然拒答時丟出 `LLMRefusal`，由上層決定如何呈現。

### D5. 成本只用有出處的價格
- `src/paperrag/llm/pricing.yaml` 每一筆都附上來源網址與讀取日期；CI 測試會檢查每筆都有來源。
- 沒有列出的模型，成本記為 `None`（未知），不做估算；Ollama 與 Fake 記為 0。
- 有處理長 context 的價格分段（gpt-6-luna 超過 272K、Claude Haiku 5.5 超過 100K）和 cache read 價格。batch 折扣、區域加價、cache write 加價則沒有計算。

### D6. 預設 `LLM_PROVIDER=fake`
- `docker compose up` 不需要任何 key 就能啟動整套服務，CI 的 smoke test 也用這個設定。
- 換成真實模型只要設定一個環境變數。

### D7. Ollama 預設模型 `llama3.2`
- **來源**：Ollama 官方 API 文件中 tool calling 範例使用的模型（https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md ，2026-12-05 讀取）。
- **尚未驗證**：這個環境擋掉 ollama.com 的模型 registry，無法實際下載模型來跑。

### D8. 依賴與映像檔
- 用 uv 與 `uv.lock` 鎖定版本；Docker 映像先安裝依賴、再複製程式碼，讓依賴層可以被快取。
- API 和 UI 共用同一個映像檔。容器以非 root 使用者（uid 1000）執行。
- Qdrant 固定在 `v1.20.3`，是 2026-12-05 Docker Hub 上的最新版。

## 階段 2：RAG

### D9. 論文鎖定版本，記錄 PDF 的 SHA256
- arXiv id 可以帶版本（`2005.11401v4`），catalog 記錄實際索引的版本與 PDF 的 SHA256。之後評測集只存 id 與版本，重跑時拿到的是同一份 PDF。
- arXiv API **不保證**依照 `id_list` 的順序回傳結果（開發時實際碰到）。因此程式以 base id 對應，不依賴順序，並有測試覆蓋這個情況。
- 依 arXiv API 使用規範，每次呼叫之間至少間隔 3 秒。

### D10. PDF 解析：保留頁碼、章節邊界，並排除參考文獻
- 用 PyMuPDF 逐頁取出文字區塊，接成一份全文，另外記錄每頁的起始位置與每個章節的起始位置。所有切塊都是這份全文的一段 `[char_start, char_end)`，所以任何策略的 chunk 都能還原出頁碼範圍與章節名稱。
- 章節標題判定：
  - PDF 有目錄（outline）時，只接受目錄**在該頁**列出的標題，忽略編號格式與大小寫，所以 `II. OVERVIEW OF RAG` 能對到目錄裡的 `Overview of RAG`。限定頁碼是為了避免圖中同名的短字串（例如 "Retrieval"）被誤判成標題，這個問題在開發時實際出現過。
  - 沒有目錄時，改用編號標題的正規式（`2.1`、`A.1`、`IV.`）加上常見章名。
- 用 PDF 內容的原始順序（`sort=False`）讀取。依座標排序會把雙欄論文的左右兩欄逐行交錯，這在 IEEE 格式的 survey 上實際發生過。
- 參考文獻（References 到下一個標題，通常是附錄）不進索引：它們充滿關鍵字卻不是證據，會干擾 BM25。附錄保留，因為實作細節常寫在附錄。
- 字級小於本文 0.8 倍的區塊（圖內文字、註腳）和單獨的頁碼會被略過。

### D11. 三種切塊策略，token 用 embedding 模型的 tokenizer 計算
- `fixed256`（重疊 32）、`fixed512`（508 個文字 token 加 [CLS]/[SEP]，重疊 64）、`section`（不跨章節，以段落為單位組成最多 400 token 的 chunk，段落太長時再依句子切）。
- 用 bge 的 wordpiece tokenizer 計數，避免 chunk 超過 512 token 被模型默默截斷。
- 預設 `section`。三種策略的檢索指標比較在階段 3 實際跑出，**目前未測**。
- 送去做 embedding、BM25 與 rerank 的文字是「論文標題 — 章節名稱\n內文」；三種策略都加上同樣的標題，比較時才公平。

### D12. BM25 放在 Qdrant 的 sparse vector，由伺服器端套用 IDF
- 文件向量只存 BM25 的 term frequency 部分（k1=1.2、b=0.75）。collection 設定 `modifier=IDF`，由 Qdrant 用目前的語料統計計算 IDF，所以新增論文後不需要重算舊文件的權重。
- 混合檢索：dense 與 BM25 各取前 50 名作為 prefetch，由伺服器以 RRF 融合，一次往返完成。
- 取捨：沒有做 stemming，平均文件長度是固定常數 256 而不是即時的語料平均（fastembed 的 Bm25 也是這樣做）。換來的好處是不需要額外依賴，結果可預期。

### D13. Cross-encoder reranker 只對前 50 名重排
- `cross-encoder/ms-marco-MiniLM-L-6-v2`，CPU 可執行。reranker 是整條流程中延遲最高的一步，實際數字由階段 3 的延遲量測產出，**目前未測**。
- API 啟動時在背景載入模型並跑一次查詢（warm-up），否則第一個使用者要多付模型載入的時間。`/health/ready` 會另外回報模型狀態。

### D14. 引用：用 [S1]..[Sk] 編號，生成後再驗證
- 模型看到的是依序編號的來源，比直接給 chunk id（例如 `2005.11401#section-0032`）更不容易抄錯。
- 回答產生後，程式逐一檢查每個標籤：不存在的編號會從答案中移除，並記入 `invalid_citations`。這個數字會用在階段 3 的引用正確率評測。
- UI 把 `[S1]` 顯示成「arXiv id + 頁碼」，展開後可以看到原文。

### D15. 拒答分兩層
- **檢索層**：reranker 給最高分 chunk 的分數低於 `REFUSAL_MIN_SCORE` 時，直接拒答，不呼叫 LLM。這樣不花 token，模型也不會看到可能被誤信的弱證據。門檻要用評測集的無解題校準（階段 3），在那之前**預設關閉**，不先猜一個值。
- **生成層**：模型被要求在證據不足時只回 `INSUFFICIENT_EVIDENCE`。串流時，開頭若可能是這個字串就先暫存，不會送到使用者畫面上。

### D16. 沒有 key 時的 Fake LLM 改成「抽取式」回答
- `LLM_PROVIDER=fake` 時，模型會引用前兩個來源的第一句。這讓 `docker compose up` 不需要 key 就能完整展示檢索、引用、頁碼與 UI，CI 也用它做端到端檢查。畫面上會明確標示 `[fake model, extractive]`。

### D17. Docker 映像檔與模型快取
- Linux 上使用 CPU 版 torch（uv 的 index 設定），避免 CUDA wheel 讓映像檔多出數 GB。
- uv 的下載快取改放在 BuildKit cache mount。原本快取被寫進映像層，佔了大約 2 GB。
- Hugging Face 模型快取放在 `appdata` volume，只有第一次啟動需要下載。
