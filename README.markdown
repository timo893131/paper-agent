# LLM Paper Assistant

用自然語言搜尋 arXiv／Semantic Scholar、上傳本地 PDF，並以向量檢索加 LLM 比較論文摘要的 Streamlit RAG 助手。

## 功能

- **自然語言指令**：以一句話搜尋、比較或列出論文，由 OpenAI 模型解析意圖與關鍵字（`src/nlp.py`）。
- **線上論文搜尋**：查詢 arXiv API 與 Semantic Scholar API，可指定筆數與最近 N 天（`src/web_search.py`）。
- **本地 PDF 上傳**：PyMuPDF 擷取標題與摘要，MD5 檔案雜湊去除重複上傳，中繼資料存 PostgreSQL（`src/pdf_processor.py`、`src/database.py`）。
- **語意檢索**：以 sentence-transformers 產生向量並存入 ChromaDB，跨資料庫論文與本地 PDF 搜尋（`src/vector_store.py`）。
- **摘要比較**：先算兩篇摘要的向量相似度，再交給 LLM 產生相同點、差異、重點的結構化比較（`src/compare.py`）。
- **PDF 匯出**：以 ReportLab 匯出比較報告與摘要（`src/ui.py`）。

## 架構

```mermaid
flowchart LR
    U[使用者] --> UI[Streamlit UI<br/>streamlit_app.py / src/ui.py]
    UI --> NLP[意圖解析<br/>src/nlp.py]
    NLP --> OAI[(OpenAI API<br/>OPENAI_MODEL /<br/>OPENAI_EMBEDDING_MODEL)]

    UI --> WS[線上搜尋<br/>src/web_search.py]
    WS --> ARX[(arXiv API)]
    WS --> S2[(Semantic Scholar API)]

    UI --> PDF[PDF 擷取與去重<br/>src/pdf_processor.py]
    PDF --> OAI
    PDF --> DB[(PostgreSQL<br/>papers 表)]

    UI --> VS[語意檢索<br/>src/vector_store.py]
    VS --> CH[(ChromaDB<br/>./chroma_db)]
    VS --> DB

    UI --> CMP[摘要比較<br/>src/compare.py]
    CMP --> ST[sentence-transformers<br/>LOCAL_EMBEDDING_MODEL]
    CMP --> OAI

    UI --> MEM[搜尋記憶<br/>src/memory_manager.py]
    MEM --> DB
    UI --> RL[ReportLab PDF 匯出]
```

## Quick start

需要 Python 3.11（`numpy==1.24.4` 沒有更新版 Python 的 wheel）與一個 PostgreSQL 資料庫。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install sentence-transformers  # 程式有用到，但尚未列在 requirements.txt
```

複製環境變數範本並填值（`.env` 已被 `.gitignore` 排除）：

```bash
cp .env.example .env
```

| 變數 | 必填 | 說明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 是 | OpenAI API key |
| `OPENAI_MODEL` | 否 | 對話模型，預設 `gpt-6-luna` |
| `OPENAI_EMBEDDING_MODEL` | 否 | OpenAI embedding 模型，預設 `text-embedding-3-small` |
| `LOCAL_EMBEDDING_MODEL` | 否 | ChromaDB 與比較用的 sentence-transformers 模型，預設 `all-MiniLM-L6-v2` |
| `SEMANTIC_SCHOLAR_API_KEY` | 否 | 提高 Semantic Scholar 速率上限 |
| `DB_HOST` `DB_PORT` `DB_NAME` `DB_USER` `DB_PASSWORD` | 是 | PostgreSQL 連線資訊；`papers` 表會在啟動時自動建立 |

啟動：

```bash
streamlit run streamlit_app.py
```

開啟 http://localhost:8501。ChromaDB 會在執行時寫入 `./chroma_db/`，這個資料夾不進版控。

## 測試

單元測試不需要 API key、網路或資料庫：OpenAI client、arXiv 請求與 sentence-transformers 都以 mock 取代。

```bash
pip install -r requirements-dev.txt
pytest
```

| 測試檔 | 涵蓋內容 |
| --- | --- |
| `tests/test_config.py` | 模型名稱的預設值與環境變數覆寫 |
| `tests/test_pdf_processor.py` | 檔案雜湊去重、PDF 標題與摘要擷取 |
| `tests/test_compare.py` | 比較報告格式（相似度分數與 LLM 輸出） |
| `tests/test_web_search.py` | arXiv Atom feed 解析 |

自我評估文件：[docs/Self_Assessment.markdown](docs/Self_Assessment.markdown)

## 詳細說明（Detailed documentation）

### Project Overview
The `llm_paper_assistant` is a Streamlit-based application designed to assist researchers in searching, uploading, and comparing academic papers from local storage, arXiv, and Semantic Scholar. It leverages natural language processing (NLP), semantic search, and vector embeddings to provide a user-friendly interface for paper management and analysis. Key features include PDF generation for comparison reports, semantic similarity analysis, and memory management for search history.

#### Objectives
- Enable users to search for papers using natural language commands.
- Support uploading and indexing local PDF papers with unique file hashes.
- Compare paper abstracts semantically, generating structured reports in English.
- Export professional PDF reports with optimized formatting (title, date, page numbers, separators).
- Ensure robust error handling and memory management for seamless user experience.

### System Architecture
The project is modular, with the following core components:
- **ui.py**: Handles the Streamlit user interface, including search, upload, and PDF generation.
- **compare.py**: Performs semantic comparison of paper abstracts using `all-MiniLM-L6-v2` embeddings and the configured OpenAI chat model (`OPENAI_MODEL`) for structured output.
- **vector_store.py**: Manages semantic search using `all-MiniLM-L6-v2` embeddings and ChromaDB for vector storage.
- **memory_manager.py**: Stores search history and paper metadata with a 30-day retention period, supporting automatic re-search for empty results.
- **pdf_processor.py**: Extracts titles and abstracts from PDFs and generates file hashes (`hashlib.md5`).
- **database.py**: Interfaces with a PostgreSQL database to store paper metadata and file hashes.
- **web_search.py**: Queries arXiv and Semantic Scholar for online papers.
- **nlp.py**: Parses user intents from natural language commands.

#### Dependencies
- Python 3.11 (`numpy==1.24.4` has no wheels for newer Python)
- Libraries: `streamlit`, `reportlab`, `sentence-transformers`, `chromadb`, `openai`, `numpy`, `tenacity`, `fitz` (PyMuPDF)
- External Services: OpenAI API (chat model set by `OPENAI_MODEL`), arXiv API, Semantic Scholar API

### Feature Description
1. **Natural Language Command Interface**:
   - Users can input commands like `search arxiv for vision transformer` or `compare arxiv paper 1 with local paper 6`.
   - Supported intents: search (arXiv, Semantic Scholar, local), compare, view history.

2. **Paper Search**:
   - **arXiv Search**: Queries arXiv for papers by keyword, returns title, abstract, and link.
   - **Semantic Scholar Search**: Searches by keyword, max results, and date range, returning detailed metadata (authors, venue, DOI).
   - **Local Search**: Queries local PDFs using semantic embeddings (`all-MiniLM-L6-v2`).

3. **Paper Upload**:
   - Upload PDF files via the sidebar, extracting title and abstract.
   - Generates unique file hashes (`hashlib.md5`) to prevent duplicates.
   - Stores metadata in PostgreSQL and embeddings in ChromaDB.

4. **Paper Comparison**:
   - Compares two abstracts semantically using `all-MiniLM-L6-v2` for similarity and the configured OpenAI chat model (`OPENAI_MODEL`) for structured output.
   - Output format: English bullet points (Similarities, Differences, Key Insights).
   - Supports comparisons between local papers, arXiv papers, or mixed sources.

5. **PDF Export**:
   - Generates comparison reports with professional formatting (title, date, page numbers, separators).
   - Uses `Helvetica` font to avoid font loading issues (`SimSun.ttf` errors).
   - Abstracts limited to 1000 characters to prevent overflow.
   - Abstract PDFs available for download via the sidebar.

6. **Memory Management**:
   - Stores search results and uploaded papers for 30 days.
   - Automatically re-searches if previous results are empty (e.g., for `compare_web_results`).
   - Tracks recent papers and commands for quick access.

### Usage Instructions
1. **Launch the App**:
   Run `streamlit run streamlit_app.py` (see Quick start) and open `http://localhost:8501`.

2. **Search for Papers**:
   - Enter commands in the main interface:
     - `search arxiv for vision transformer`: Lists arXiv papers.
     - `search semantic for vit max 5 last 30 days`: Lists Semantic Scholar papers.
     - `query local for transformer`: Searches local PDFs.
   - Click "➕ Import Paper" to save papers to the database.

3. **Upload Papers**:
   - Use the sidebar "Upload PDF" section to upload PDFs.
   - Preview the first page and check for duplicate warnings.

4. **Compare Papers**:
   - Use commands like:
     - `compare local paper 1 with paper 2`: Compares two local papers.
     - `compare arxiv paper 1 with local paper 6`: Compares an arXiv paper with a local one.
     - `compare arxiv paper 1 with paper 2`: Compares two arXiv papers.
   - View the comparison result and click "📥 Export Comparison PDF".

5. **Download Abstract PDFs**:
   - In the sidebar, select a paper from the "Download Abstract PDF" dropdown.
   - Click "📄 Download Abstract PDF" to generate a formatted PDF.

6. **View History**:
   - Enter `/history` to list recent papers in the database.

### Troubleshooting
- **PDF Chaos Issue**:
  - **Problem**: Chinese text appears as spaces or boxes.
  - **Solution**: Current version uses `Helvetica`, which does not support Chinese. To display Chinese:
    1. Download `SimSun.ttf` and place it in the project root.
    2. Update `ui.py`:
       ```python
       from reportlab.pdfbase import pdfmetrics
       from reportlab.pdfbase.ttfonts import TTFont
       pdfmetrics.registerFont(TTFont('SimSun', 'SimSun.ttf'))
       c.setFont("SimSun", 16)  # Apply to titles
       ```
- **Empty Search Results**:
  - **Problem**: "Previous search results are empty" error.
  - **Solution**: The system auto-researches using the last keyword. Ensure network connectivity and valid keywords.
- **OpenAI API Errors**:
  - **Problem**: "GPT comparison failed" or API connection issues.
  - **Solution**: Verify `OPENAI_API_KEY` in `.env`. For persistent issues, consider local models (see Future Improvements).
- **Database Connection**:
  - **Problem**: Cannot connect to PostgreSQL.
  - **Solution**: Check the `DB_*` values in `.env` and ensure PostgreSQL is running.
- **ChromaDB Issues**:
  - **Problem**: Semantic search fails.
  - **Solution**: Verify `./chroma_db` directory exists and has write permissions.

### Future Improvements
- **Chinese Support**: Integrate `SimSun` or `NotoSansCJKsc` fonts, or translate Chinese abstracts to English using `Helsinki-NLP/opus-mt-zh-en`.
- **Remove OpenAI Dependency**: Replace the configured OpenAI chat model (`OPENAI_MODEL`) with local models like `LLaMA` or `BERT` for comparison generation.
- **Enhanced PDF Styling**: Add logos, colored headers, or customizable margins.
- **Advanced Search**: Support Boolean queries or filters (e.g., by year, author).
- **Performance Optimization**: Cache embeddings in ChromaDB for faster searches.
