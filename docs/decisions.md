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
