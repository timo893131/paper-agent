-- script/init_db.sql
-- Run in psql connected to the default postgres database.
-- Use the same name as DB_NAME in .env.

CREATE DATABASE llm_papers;

\c llm_papers

-- Same schema as src/database.py
CREATE TABLE IF NOT EXISTS papers (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT,
    source TEXT, -- 'internal_upload', 'web_upload', 'web_search', ...
    file_hash TEXT UNIQUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
