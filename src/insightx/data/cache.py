from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pandas as pd

from src.insightx.config import CACHE_DB_PATH, get_analysis_end_year, get_analysis_start_year, normalize_topic_key


def get_cache_connection():
    return sqlite3.connect(CACHE_DB_PATH)


def init_cache_db() -> None:
    conn = get_cache_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS cached_papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic_key TEXT NOT NULL,
                original_topic TEXT NOT NULL,
                cached_at TEXT NOT NULL,
                title TEXT,
                abstract TEXT,
                published TEXT,
                year INTEGER,
                month INTEGER,
                future_scope TEXT,
                topic TEXT,
                arxiv_category TEXT,
                search_query_used TEXT,
                relevance_score REAL,
                primary_category TEXT,
                authors_json TEXT,
                journal_ref TEXT,
                doi TEXT,
                pdf_url TEXT,
                entry_id TEXT
            )
            """
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cached_papers_topic_key ON cached_papers(topic_key)")
        conn.commit()
    finally:
        conn.close()


def enforce_analysis_year_window(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "year" not in df.columns:
        return df
    filtered_df = df.copy()
    filtered_df["year"] = pd.to_numeric(filtered_df["year"], errors="coerce")
    filtered_df = filtered_df[
        (filtered_df["year"] >= get_analysis_start_year()) &
        (filtered_df["year"] <= get_analysis_end_year())
    ].copy()
    if "published" in filtered_df.columns:
        filtered_df["published"] = pd.to_datetime(filtered_df["published"], errors="coerce")
    return filtered_df


def ensure_core_paper_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    normalized_df = df.copy()
    defaults = {
        "title": "",
        "abstract": "",
        "future_scope": None,
        "topic": "",
        "primary_category": "",
        "arxiv_category": "",
        "search_query_used": "",
        "pdf_url": "",
        "entry_id": "",
        "relevance_score": 0.0,
    }
    for column, default_value in defaults.items():
        if column not in normalized_df.columns:
            normalized_df[column] = default_value
    normalized_df["title"] = normalized_df["title"].fillna("").astype(str)
    normalized_df["abstract"] = normalized_df["abstract"].fillna("").astype(str)
    normalized_df["relevance_score"] = pd.to_numeric(normalized_df["relevance_score"], errors="coerce").fillna(0.0)
    return normalized_df


def load_cached_papers(topic: str) -> pd.DataFrame:
    topic_key = normalize_topic_key(topic)
    if not topic_key:
        return pd.DataFrame()
    conn = get_cache_connection()
    try:
        rows = pd.read_sql_query(
            """
            SELECT title, abstract, published, year, month, future_scope, topic,
                   arxiv_category, search_query_used, relevance_score, primary_category,
                   authors_json, journal_ref, doi, pdf_url, entry_id
            FROM cached_papers
            WHERE topic_key = ?
            ORDER BY relevance_score DESC
            """,
            conn,
            params=(topic_key,),
        )
    finally:
        conn.close()
    if rows.empty:
        return pd.DataFrame()
    rows["authors"] = rows["authors_json"].apply(lambda x: json.loads(x) if isinstance(x, str) and x else [])
    rows.drop(columns=["authors_json"], inplace=True)
    rows["published"] = pd.to_datetime(rows["published"], errors="coerce")
    return ensure_core_paper_columns(enforce_analysis_year_window(rows))


def save_papers_to_cache(topic: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    topic_key = normalize_topic_key(topic)
    now_str = datetime.now().isoformat()
    conn = get_cache_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM cached_papers WHERE topic_key = ?", (topic_key,))
        records = []
        for _, row in df.iterrows():
            published_value = row.get("published")
            published_str = pd.to_datetime(published_value).isoformat() if pd.notna(published_value) else None
            authors_json = json.dumps(row.get("authors", [])) if isinstance(row.get("authors", []), list) else "[]"
            records.append(
                (
                    topic_key,
                    topic,
                    now_str,
                    str(row.get("title", "")),
                    str(row.get("abstract", "")),
                    published_str,
                    int(row.get("year")) if pd.notna(row.get("year")) else None,
                    int(row.get("month")) if pd.notna(row.get("month")) else None,
                    str(row.get("future_scope", "")) or None,
                    str(row.get("topic", topic)),
                    str(row.get("arxiv_category", "")),
                    str(row.get("search_query_used", "")),
                    float(row.get("relevance_score", 0)),
                    str(row.get("primary_category", "")),
                    authors_json,
                    str(row.get("journal_ref", "")),
                    str(row.get("doi", "")),
                    str(row.get("pdf_url", "")),
                    str(row.get("entry_id", "")),
                )
            )
        cursor.executemany(
            """
            INSERT INTO cached_papers (
                topic_key, original_topic, cached_at, title, abstract, published, year, month,
                future_scope, topic, arxiv_category, search_query_used, relevance_score,
                primary_category, authors_json, journal_ref, doi, pdf_url, entry_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    finally:
        conn.close()


def clear_cache_for_topic(topic: str) -> int:
    topic_key = normalize_topic_key(topic)
    if not topic_key:
        return 0
    conn = get_cache_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM cached_papers WHERE topic_key = ?", (topic_key,))
        conn.commit()
        return int(cursor.rowcount or 0)
    finally:
        conn.close()
