# 截圖說明

全部是 2026-12-07 在開發環境實際執行的畫面，沒有任何假資料：
- 服務：docker compose 的 Postgres 與 Qdrant，API（uvicorn）與 Streamlit 直接在主機上跑。
- 索引：評測用的 25 篇論文，只建 section 切塊；另有 1 篇之前加入的論文，所以清單是 26 篇。
- 拒答門檻：`REFUSAL_MIN_SCORE=3.6887`。
- LLM：Groq，ingest 關閉。

畫面上的回答與延遲是單次執行的例子，**不是評測結果**；評測結果在 `results/`。

| 檔案 | 內容 | 模型 |
| --- | --- | --- |
| `ask.png` | Ask 頁：單篇問題的回答、引用、延遲與 token（下方 caption） | `openai/gpt-oss-120b` |
| `traces.png` | Traces 頁打開階段 5 **評測**附帶的 trace（test 題 q080，judge 判正確）：每一步的延遲占比與 token、最後的回答與引用。來源 `results/answer/20261207-071957-5630294-agent/traces/1ee8b2147926.json` | `openai/gpt-oss-120b` |
| `traces-log.png` | Traces 頁的 query log：最近查詢的統計與列表。多數 Agent 執行是 `error`，因為截圖當天 Groq 免費額度已用完；每次執行記錄了被限流的次數與重試等待時間 | 兩者皆有 |
| `agent.png` | Agent 頁：每一步即時出現。這次以**拒答**結束：模型把 DPR 的 arXiv id 記錯（2004.08909，正確是 2004.04906），工具回報沒有索引後，它仍用同一個錯誤 id 搜尋，再去 arXiv 查，最後判斷證據不足 | `openai/gpt-oss-20b` |
| `retrieval.png` | Retrieval 頁：同一個查詢在四種檢索方式的排序（不呼叫 LLM） | — |
| `evaluation-*.png` | Evaluation 頁：直接讀 `results/` 的檢索、Agent 對一般 RAG、微調表格 | — |

為什麼 Agent 頁不是 `gpt-oss-120b`：截圖當天評測已用掉 120b 每日 20 萬 token 的額度，重試三次都在第一或第二步被限流。改用額度另計的 `gpt-oss-20b`，它的 Agent 表現明顯較差（上面的 id 錯誤）。這幾次 20b 執行也找到兩個問題，已修正並記在 [D44](../decisions.md)：
- 搜尋沒有索引的 id 時原本會靜靜地回 0 筆。
- 提示裡提到了這次執行沒有提供的工具。
