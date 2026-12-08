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

## 階段 3：評測

### D18. 用 OpenAI 相容的 Chat Completions provider 接免費模型（Groq）
- 評測需要真實 LLM 跑近百題，再用另一個模型當 judge。使用者要求免費方案，所以選 Groq 的免費額度：它提供 OpenAI 相容 API，同一個 provider 也能接 vLLM、Together、OpenRouter、LM Studio 等，只要換 `LLM_BASE_URL`。
- 為什麼不直接重用 `OpenAIProvider`：那個 provider 走 Responses API，相容服務大多只實作 Chat Completions。
- 處理的差異：
  - Groq 把 usage 放在 `x_groq.usage`，串流時也要從那裡讀。
  - 有些推理模型會把思考過程放在 `<think>…</think>` 內輸出，串流時要能跨 chunk 濾掉。
  - 免費額度每分鐘 token 數很低（實測回應標頭：每個模型每分鐘 8000 token），429 交給 SDK 依 `Retry-After` 重試（`LLM_MAX_RETRIES`，預設 8 次）。
- key 不進 repo：雲端環境由 proxy 注入，本機放 `.env`（`.env.example` 只有變數名稱）。

### D19. 評測集：鎖定版本的 25 篇論文，gold 由 quote 位置決定
- `evals/corpus.yaml` 只存 arXiv id、版本和 PDF 的 SHA256，不存 PDF。`paperrag eval corpus` 下載後比對雜湊，不一致就失敗。
- 評測用獨立的 Qdrant collection（前綴 `eval_`）與 catalog 表（`eval_papers`），不會和使用者自己加的論文混在一起，結果才可重現。
- 每題的 evidence 是「論文、頁碼、原文 quote」。評測時把 quote 定位到解析後全文的字元區間，**任何 chunk 只要涵蓋 quote 的一半以上就算相關**。因此同一份題目能公平地評 3 種切塊策略，換策略不用重標。
- 一題有多個 evidence 時，Recall@k 算的是「前 k 名涵蓋了幾成 evidence」，而不是「有沒有命中任一個相關 chunk」，比較題才不會只找到一篇就算滿分。
- nDCG 的理想排序用「索引中所有相關 chunk」計算（從 Qdrant 取出這些論文所有 chunk 的區間），而不是只看取回的結果。

### D20. 題目由 LLM 撰寫，自動檢查加人工分層抽查
- 97 題（單篇 72、跨篇比較 10、無解 15）由我在 session 中讀論文撰寫，標記 `author: llm-candidate`。
- 自動檢查與人工抽查的方法見 [eval-review.md](eval-review.md)。
- 無解題的設計：題目和語料主題相關（例如問 Matryoshka embedding、Qdrant 參數），讓檢索一定會撈到看似相關的段落，才測得出拒答能力。題目附 `absent_terms`，驗證程式確認這些詞不出現在 25 篇的任何位置。比對是去掉空白後的子字串比對，所以短詞（例如 `DPO`、`LoRA`）容易誤中其他字，題目只用夠長、夠特定的詞。

### D21. 拒答門檻用 dev/test 切分校準
- 檢索層門檻作用在 reranker 最高分上。題目依題型排序後交錯分成 dev／test 各半；在 dev 上找讓 balanced accuracy（正確拒答率與 1−誤拒率的平均）最高的門檻，平手時選誤拒較少的，最後只在 test 上回報。
- 只在同一組題目上調門檻再回報，數字會偏樂觀；切開才知道門檻能不能推廣。題目少（無解題 15 題，test 只有 7 題），所以結果附上題數，不只給百分比。

### D22. 回答品質：規則評分加上另一家族的 LLM judge
- 規則（不需要 LLM，結果確定）：
  - 引用精確率：被引用的 chunk 中，與 gold evidence 重疊的比例。這是下限，因為非 gold 的 chunk 也可能支持陳述。
  - 證據召回率：gold evidence 中被至少一個引用涵蓋的比例。
  - 無效引用：模型編出來、被 `check_citations` 移除的標籤。
- LLM judge：
  - 正確性：對照參考答案，判為 correct / partial / incorrect。
  - 忠實度：把回答拆成原子陳述，只有「它引用的來源確實寫了」才算支持。沒有引用的陳述一律不支持，所以這個指標同時要求「有根據」與「引用對」。
- judge 使用和生成模型不同家族的模型。MT-Bench 論文（2306.05685，評測語料之一）量到 GPT-4 當 judge 時偏好自己的回答，勝率高 10%；Claude-v1 高 25%。
- 生成與 judge 在兩個執行緒並行，兩個模型的速率限制可以重疊使用。每題寫完就存檔，中斷後可用 `--resume` 接續。
- judge 關閉推理（`reasoning_effort=none`）、輸出上限 900 token。原因是 Groq 免費額度限制 judge 模型每分鐘只能輸出 1000 token，超過的請求直接被拒（不是排隊），開著推理時 40 題中有 30 題因此失敗。取捨是 judge 少了推理步驟，可能較不準；所有回答都用同一組 judge 設定重新評分（`--rejudge`），結果檔的 `config.json` 記錄這些設定。
- 免費額度每個生成模型每天 200k token，97 題超過一天的額度：最終結果中成功的生成呼叫就用了約 20.6 萬 token（`metrics.json` 的 generator_tokens），還沒算中途失敗的嘗試。中斷後 `--resume` 保留已產生的回答，只補缺的題目、只評未評的回答；`metrics.json` 標示 `complete`，未完成的結果不會被 `eval report` 印成表格。

### D23. 每個結果都能追溯到 commit
- 結果放在 `results/<kind>/<UTC 時間>-<commit>/`，內含 `config.json`（commit、是否有未提交修改、題目檔與語料檔的雜湊、模型、門檻來源）、`metrics.json`、`per_question.jsonl`。
- 有未提交的修改時，run id 會帶 `-dirty`。README 只引用乾淨 commit 跑出的結果。
- 接續（`--resume`）時保留原本的 `config.json`，另外在 `resumes` 記錄每次接續的 commit、judge 設定與動作（例如 `recheck_citations`）。
- 信賴區間用 bootstrap（2000 次，以題目為單位重抽）。題目數不到 100，所以比較兩個設定時要看區間，不能只看平均。

### D24. 檢索結果必須是確定性的
- Qdrant 以 RRF 融合時常出現完全同分（兩個 chunk 在兩份清單的名次組合相同），伺服器回傳同分結果的順序不固定。實測同一查詢連跑兩次，40 題中有 12 題排序不同，兩次評測的 Recall@1 也因此不同。
- 改法：多取 10 筆，依（分數由高到低, chunk id）排序後再截斷到 k。代價是每次多傳 10 筆 payload，好處是評測可重現，也讓 `--recheck-citations` 能可靠地還原模型當時看到的來源。

### D25. 引用格式要容忍模型的變體
- 規定的格式是 `[S1]`，但 gpt-oss 實際會寫 `【S1】`、`【S2†L10-L15】`、`[​S2]`、`(S1)`。與其在 prompt 裡加更多規則（不保證有效，也會因模型而異），不如在解析時正規化；測試涵蓋每一種實際看過的寫法。
- 誤判風險：`(S1)` 這種括號寫法理論上可能是內文。但來源標籤 `S` 加數字只會出現在我們給的 prompt 裡，所以風險很低。

## 階段 4：微調

### D26. 依論文切分，test 就是評測語料
- 同一篇論文的段落不能同時出現在訓練與評測，否則模型可能只是記住了那篇論文的用詞。所以切分單位是論文：test = 評測用的 25 篇，train 120 篇、val 15 篇另外從 arXiv 搜尋。
- 搜尋用 20 個主題查詢（RAG、dense retrieval、rerank 等），要求所有詞都出現、限定 cs.CL / cs.IR、2019 年後，並排除標題含 survey / review 的論文。第一版只用關鍵字搜尋，混進了重力波等無關論文，才加上這些條件。
- 選出的清單（含版本號）鎖在 `evals/finetune_split.yaml`，重跑不會換論文。`paperrag ft split` 檢查三組沒有交集，CI 也跑這項檢查。

### D27. 合成問題用 Colab 上的開源模型，不需要 key
- 使用者要求免費方案，Colab T4 跑得動 Qwen2.5-1.5B-Instruct（fp16 約 3 GB），所以預設用它產生問題，不需要任何 API key；`--generator llm` 可改用任何已設定的 LLM provider。
- greedy decoding，同一個 commit 重跑產生相同的問題（在同一種硬體上）。
- 取捨：1.5B 模型的問題品質可能不如大型模型。所以加上 D28 的過濾，並把每個原始輸出存在 `raw_queries_*.jsonl`，可以抽查。

### D28. 過濾合成問題
- 丟掉：空白或長度不在 5–40 字、指涉段落本身（「this passage」）、含引用編號（`[7]`）、連續 8 個字照抄段落、與評測題 Jaccard ≥ 0.5、重複。
- 和評測題比對是為了避免評測洩漏：即使論文不同，問題模板太像也會讓評測偏樂觀。
- 每一類被丟掉的數量寫在 `data_stats.json`，結果可以檢查過濾是否太嚴或太鬆。

### D29. hard negative 用 NV-Retriever 的 TopK-PercPos
- 每個 (問題, 段落) 配一個 hard negative：原始模型在**其他論文**的段落中排名最高、但相似度低於正例 95% 的段落。
- 只取其他論文，是因為同一篇論文的其他段落常常也能回答問題；95% 門檻則排除和正例幾乎一樣像的段落，因為它們很可能是沒標到的正例（false negative）。這是 NV-Retriever（Moreira et al., 2024）比較多種方法後效果最好的設定。
- 搜尋範圍是所有 train 段落，不只前 30 名；只取前 30 名時有些問題找不到合格的負例。

### D30. 訓練：MNRL，依 val 選 epoch
- MultipleNegativesRankingLoss 搭配 hard negative，同 batch 其他段落也當負例。實際用它的 GradCache 版本（`CachedMultipleNegativesRankingLoss`，每次只編碼 16 筆）：第一次在 Kaggle T4 上跑，batch 64 ×（問題、正例、負例）× 512 token 用完 16 GB 顯存而失敗。GradCache 的梯度和一般版本數學上相同，batch 仍是 64，只是多花一些時間；改小 batch 則會減少 in-batch 負例，改變訓練本身。用 `NO_DUPLICATES` batch sampler，避免同一段落在同一 batch 出現兩次而變成錯誤的負例。
- 每個 epoch 在 val（15 篇論文的所有段落）上算 MRR@10，保留最佳的 checkpoint；訓練前先算一次原始模型的 val 分數。微調後沒有比較好時，`ft train` 會印出「NOT improved」，結果照實回報，不換設定重跑到好看為止。
- 超參數（lr 2e-5、batch 64、3 epoch、warmup 10%）是 sentence-transformers 文件的常用值，沒有在 test 上調。

### D31. 評測用嵌入式 Qdrant，並驗證和伺服器結果相同
- Colab 跑 Docker 不方便，所以 `ft evaluate --memory` 用 `QdrantClient(":memory:")` 與記憶體內的 catalog。
- 換後端可能讓數字不能比較，所以本機用原始 bge-small 跑一次，四種檢索方式的 Recall@1、MRR@10、nDCG@10 都和階段 3 伺服器版結果完全相同，才採用。
- 原始模型與微調模型都在 Colab 上重跑，比較的兩邊用同一個後端與同一份程式。

### D32. 回傳的 zip 不含權重，推到 HF 要先問
- `ft bundle` 只打包結果檔、訓練 log、資料統計和問題（段落只存 id，不含論文全文）。模型權重 130 MB，放進 repo 不合適；要公開的話推到使用者的 Hugging Face，notebook 預設不推。
- arXiv 下載 135 篇論文時會遇到 429/503，所以所有 arXiv 請求都會重試（最多 5 次，指數退避，遵守 `Retry-After`，上限 300 秒）。


### D33. 主要在 Kaggle 跑，Colab notebook 保留為備用
- Kaggle 免費 GPU 可以從這個雲端 session 用 [kaggle-gpu-runner](https://github.com/timo893131/kaggle-gpu-runner) 送出與監看，結果直接下載回來，使用者不用手動操作 notebook、上傳 zip；Colab 只能手動執行。
- 分成兩個階段：`data`（產生問題、挖負例）和 `train`（訓練與評測）。`train` 讀 `data` 的輸出，所以訓練或評測出錯時不必重新產生資料。
- Kaggle 映像的 Python 版本不一定是 3.12，所以 `scripts/kaggle_setup.sh` 另建 uv 環境；torch 用映像原本的版本與 CUDA build，從 PyTorch 的 index 安裝，才能配合映像的 GPU driver。環境建好後先確認 CUDA 可用，不可用就直接失敗，不會在 CPU 上慢慢跑。
- Kaggle 會 clone repo，所以 repo 必須是 public；token 不放進 repo URL（會出現在 notebook 程式碼裡）。
- 下載輸出時排除段落全文與原始輸出；模型權重只下載到 session 暫存區，不進 repo。

### D34. 微調結果照實回報：test 上不顯著，reranker 後沒有差別
- 比較兩個模型時用**成對** bootstrap（同一題兩個模型的分數相減，再對差值重抽樣，`paperrag ft compare`），而不是看兩個各自的信賴區間是否重疊：兩個區間重疊不代表差異不顯著，差值的區間才回答「哪個比較好」。
- 結果：dense 檢索的 MRR@10 +0.035，但 82 題上的差值區間包含 0；加上 reranker 後指標完全相同。val 上的改善（0.577 → 0.615）比 test 明顯，因為 val 和訓練資料是同一種合成問題。
- 不因為結果不顯著就換超參數再跑到好看為止：那等於在 test 上調參。可能的下一步記錄在這裡，但沒有做：更大的生成模型或人工篩選問題、更多訓練論文、用 val 選學習率。
- 因此系統預設仍用原始 bge-small；微調模型的價值在不用 reranker 的低延遲情境。

## 階段 5：Agent

### D35. 自寫 tool-calling loop，最後一步不給工具
- 計畫裡就決定不用 LangGraph（[PLAN](PLAN.md) §3）：需要的只是「模型呼叫工具 → 執行 → 回傳結果」的迴圈加上預算，約 200 行，而且要能換供應商、每一步都存進 trace。
- 三種預算：模型呼叫次數（預設 8）、工具呼叫次數（16）、整次執行的 token 數（60k）。用完時最後一次模型呼叫**不提供工具**，並告訴模型直接作答，所以每次執行一定以「有引用的答案」或「拒答」結束，不會無限迴圈，也不會沒有輸出。
- 工具參數錯誤、工具本身失敗（例如 arXiv 逾時）時，錯誤訊息回給模型，讓它換參數再試；只有 LLM 呼叫失敗才結束整次執行。

### D36. 引用沿用 RAG 的格式與檢查
- `search_papers` 回傳的段落在整次執行中編號 S1、S2……，同一個 chunk 再被搜到時沿用原本的編號。最終答案用和一般 RAG 相同的 `check_citations`：模型編的標籤會被移除並記錄。
- 好處是 agent 的答案可以直接用階段 3 的評分程式（規則 + judge）評分，和一般 RAG 比較時，差別只在產生答案的方式。

### D37. 每一步都存進 trace
- 每次模型呼叫記錄輸出文字、要呼叫的工具與參數、token、成本、延遲；每次工具呼叫記錄參數、結果摘要（段落只存編號、論文、分數，不存全文）、延遲、錯誤。整次執行存成一個 JSON（`data/traces/<run_id>.json`），API 用 `GET /v1/agent/runs/{id}` 讀取。
- 先用檔案而不是 Postgres：trace 是整份讀寫、不需要關聯查詢，檔案最簡單也方便附在評測結果裡（`results/answer/<run>/traces/`）。階段 6 的查詢紀錄頁需要跨 run 查詢時再搬進 Postgres。
- run id 來自 URL，只接受英數字與連字號，避免路徑穿越。

### D38. 下載新論文是可關閉、有上限的動作
- `ingest_paper` 會改變索引（之後所有查詢都看得到），而且一篇要幾秒到一分鐘，所以每次執行最多 3 篇，可以用 `AGENT_ALLOW_INGEST=false` 關閉；API 的請求只能關閉、不能在伺服器關閉時打開。
- 評測時一律關閉：評測索引必須是鎖定的 25 篇論文。

### D39. 調 prompt 只看 dev 題
- 第一次用真實模型跑 q073（dev 題）時，agent 沒有先查論文 id 就搜尋，漏掉三篇中的一篇，最後整題拒答。據此在 prompt 加了三條一般性規則：先用 `list_papers` 查 id、找不到時換說法再搜、只能回答部分時就回答部分（一般 RAG 的 prompt 本來就有最後一條）。
- 調整只看 dev 的比較題（q073、q075、q077、q079、q081，沿用階段 3 的 dev/test 切分），test 的比較題在 prompt 定案後才跑，分開回報。題目少，所以結果附上題數。

## 階段 6：可觀測性、介面與文件

### D40. 查詢紀錄搬進 Postgres，一般 RAG 也存成 trace
- **決定**：API 收到的每個問題（`/v1/ask`）和每次 agent 執行都寫進 Postgres 的 `query_log` 表。表上有摘要欄位（種類、狀態、延遲、token、成本、HTTP 重試），完整 trace 放在一個 jsonb 欄位。一般 RAG 的回答也轉成同一種 trace 格式：一個檢索步驟加一個 LLM 步驟。
- **理由**：
  - D37 預告過，等需要跨 run 查詢時才搬。Traces 頁要依種類與狀態篩選，還要算最近 N 次的延遲 p50/p95、token、被限流的次數，這些都是跨 run 的查詢。摘要欄位加上索引就能做，不必每次讀進所有 JSON。
  - 兩種請求共用一種格式，同一個頁面、同一套統計就能涵蓋兩者，也能直接比較兩者的代價。
- **取捨**：
  - 統計（百分位數等）在 Python 端計算，SQL 只負責篩選和排序。這樣檔案版和 Postgres 版用同一段程式，結果一定一致。資料量大時應該改成在 SQL 裡算。
  - 寫入失敗只記 log，不影響已經送給使用者的答案（`save_quietly`）。
  - 評測結果附帶的 trace 仍然是檔案（`results/answer/<run>/traces/`），因為它們要跟著結果一起進 repo。
  - 測試預設用檔案版（`TRACE_BACKEND=file`），Postgres 版由 integration 測試涵蓋。

### D41. 記錄每次 LLM 呼叫背後的 HTTP 重試
- **決定**：三個雲端 provider 的 HTTP client 都掛上 httpx event hook，記錄每次呼叫實際送出幾次請求、收到幾次 429 和 5xx，以及從第一次到最後一次請求間隔多久。結果放在 `LLMResponse.http`，並寫進 trace 的 LLM 步驟。
- **理由**：
  - 階段 3 的回答評測中，LLM 呼叫的 p50 約 20 秒，最快的一次卻不到 1 秒。當時推測時間多半花在 SDK 自動重試 429，但結果檔沒有記錄重試次數，無法證實（README「回答品質」）。
  - 不自己重寫重試邏輯：SDK 已經會讀 Retry-After，只缺一個計數器。
- **細節**：一次 SDK 呼叫（含所有重試）都在同一個 thread 上完成，所以用 thread-local 存計數器，同時處理的其他請求不會混進來。串流呼叫只追蹤到收到第一個 chunk 為止，因為重試只會發生在那之前。
- **限制**：Ollama 是本機服務、不會被限流，所以沒有記錄（顯示「未記錄」）。本階段之前的結果檔也沒有這些欄位，不回頭補。

### D42. 介面：六頁，評測頁直接讀結果檔
- **決定**：Streamlit 拆成六頁：Ask、Agent、Papers、Retrieval、Traces、Evaluation。前四頁和 Traces 是 API 的 client。Evaluation 頁直接讀 repo 裡的 `results/`，每張表下方標示來源檔，題目沒跑完時會明確寫出「未測」。
- **理由**：
  - 評測數字是已經 commit 的檔案，不是服務的狀態。直接讀檔有兩個好處：沒有 API 和 LLM key 也能看評測；畫面上的數字一定和 README 引用的是同一個檔案。
  - 讀檔的邏輯放在 `paperrag.eval.browse`，只讀不算。測試用 Streamlit 的 AppTest，對真實的結果檔把頁面跑一次。
- **取捨**：image 多了 `results/`（約 3 MB）。Streamlit 外觀有限，但這個專案的重點是後端與評測（PLAN §8 的決定）。

### D43. 截圖用真實執行，不做假資料
- README 的截圖是本機用 docker compose 的 Postgres 與 Qdrant、索引評測用的 25 篇論文、Groq `openai/gpt-oss-120b` 實際跑出來的畫面，截圖時間與設定記在 `docs/screenshots/README.md`。截圖中的回答與延遲只是單次執行的例子，不是評測結果。

### D44. Agent 只跟模型提起這次執行真的有的工具
- **發現**：截圖用的實際執行中（gpt-oss-20b，關閉 ingest），模型把 DPR 的 arXiv id 記錯成 2004.08909：
  - 工具原本對沒有索引的 id 靜靜地回傳 0 筆，模型就換說法連搜三次，把預算用完。
  - 改成回錯誤之後，錯誤訊息和 system prompt 都提到 `ingest_paper`，但這次執行沒有提供這個工具。模型照樣嘗試呼叫，兩次都被 Groq 以 400 拒絕。
  - 兩次執行的 trace 都在本機的 query log；截圖見 `docs/screenshots/`。
- **決定**：
  - `search_papers` 遇到沒有索引的 id 時直接回錯誤，指出是哪些 id，並提示用 `list_papers` 查。
  - 錯誤訊息與 system prompt 只提這次執行有提供的工具。關閉 ingest 時，prompt 改說「這次執行不能加入論文」。
- **對既有結果的影響**：階段 5 的 Agent 評測是在關閉 ingest 的情況下跑的，當時的 prompt 仍提到 `ingest_paper`。這次修改會改變評測時的 prompt，但**沒有重跑評測，影響未測**。README 的 Agent 結果仍是舊 prompt 的結果。

### D45. 錯誤訊息不留帳號識別資訊
- **發現**：驗收時掃描 repo，3 個已 commit 的 Agent trace 檔中，Groq 的 429 錯誤訊息包含帳號的 organization id。它不是金鑰，但屬於帳號識別資訊，而 trace 會存進 query log 與結果檔。
- **決定**：
  - OpenAI 相容 provider 產生錯誤訊息時，把 `org_…` 換成 `org_<redacted>`，有測試覆蓋。
  - 那 3 個檔案用新 commit 遮掉同樣的字串，其他內容不變。依專案規則不改寫 git 歷史，所以舊 commit 裡仍查得到原值。
