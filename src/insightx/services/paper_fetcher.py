from __future__ import annotations

import time
from typing import Any, Dict, List

import arxiv
import pandas as pd
import streamlit as st

from src.insightx.config import MIN_RELEVANCE_SCORE, get_analysis_year_range, get_target_papers_per_year
from src.insightx.data.cache import enforce_analysis_year_window, ensure_core_paper_columns, load_cached_papers, save_papers_to_cache
from src.insightx.services.topic_analysis import get_best_arxiv_category


def test_arxiv_connection():
    try:
        search = arxiv.Search(query="cat:cs.AI", max_results=3)
        client = arxiv.Client(page_size=10, delay_seconds=3, num_retries=2)
        results = list(client.results(search))
        return len(results) > 0, f"Found {len(results)} papers"
    except Exception as exc:
        return False, str(exc)


def fetch_with_retry(
    search_query: str,
    max_retries: int = 2,
    base_delay: int = 7,
    max_results: int = 100,
    page_size: int = 40,
):
    for attempt in range(max_retries):
        try:
            client = arxiv.Client(page_size=page_size, delay_seconds=base_delay, num_retries=2)
            search = arxiv.Search(
                query=search_query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
                sort_order=arxiv.SortOrder.Descending,
            )
            return list(client.results(search)), None
        except Exception as exc:
            if attempt == max_retries - 1:
                return None, str(exc)
            time.sleep(base_delay * (2 ** attempt))
    return None, "Max retries exceeded"


def extract_future_scope(abstract: str):
    if not abstract:
        return None
    sentences = abstract.split(". ")
    indicators = ["future", "further", "additional", "next", "planned", "potential", "challenge", "extend", "improve"]
    matches = [sentence for sentence in sentences if any(token in sentence.lower() for token in indicators)]
    return ". ".join(matches[-3:]) if matches else None


def calculate_paper_relevance(paper, user_topic: str, analysis: Dict[str, Any]) -> int:
    score = 0
    user_topic_lower = user_topic.lower()
    title_lower = paper.title.lower()
    abstract_lower = paper.summary.lower()
    if user_topic_lower in title_lower:
        score += 20
    elif user_topic_lower in abstract_lower:
        score += 15
    for phrase in analysis.get("exact_phrases", []):
        phrase_clean = phrase.strip('"').lower()
        if phrase_clean in title_lower:
            score += 15
        elif phrase_clean in abstract_lower:
            score += 10
    for kw in analysis.get("core_keywords", [])[:5]:
        kw_lower = kw.lower()
        if kw_lower in title_lower:
            score += 8
        elif kw_lower in abstract_lower:
            score += 5
    for kw in analysis.get("related_keywords", [])[:5]:
        kw_lower = kw.lower()
        if kw_lower in title_lower:
            score += 3
        elif kw_lower in abstract_lower:
            score += 2
    if getattr(paper, "published", None):
        if paper.published.year >= 2024:
            score += 5
        elif paper.published.year >= 2022:
            score += 3
        elif paper.published.year >= 2020:
            score += 1
    return score


def create_paper_dict(result, topic: str, category: str, query: str, relevance_score: int) -> Dict[str, Any]:
    return {
        "title": result.title,
        "abstract": result.summary,
        "published": result.published,
        "year": result.published.year,
        "month": result.published.month,
        "future_scope": extract_future_scope(result.summary),
        "topic": topic,
        "arxiv_category": category,
        "search_query_used": query,
        "relevance_score": relevance_score,
        "primary_category": result.primary_category,
        "authors": [author.name for author in result.authors][:3],
        "journal_ref": getattr(result, "journal_ref", ""),
        "doi": getattr(result, "doi", ""),
        "pdf_url": result.pdf_url,
        "entry_id": result.entry_id,
    }


def fetch_papers_for_any_topic(user_topic: str, analysis: Dict[str, Any], search_queries: List[str], use_cache: bool = True) -> pd.DataFrame:
    if use_cache:
        cached_df = load_cached_papers(user_topic)
        if not cached_df.empty:
            st.success(f"Loaded {len(cached_df)} cached papers for '{user_topic}'.")
            return cached_df
    connection_ok, message = test_arxiv_connection()
    if not connection_ok:
        st.error(f"arXiv API connection failed: {message}")
        return pd.DataFrame()
    primary_category = get_best_arxiv_category(analysis)
    papers_found = set()
    all_papers: List[Dict[str, Any]] = []
    years = get_analysis_year_range()
    progress = st.progress(0)
    for idx, year in enumerate(years):
        start_date = f"{year}01010000"
        end_date = f"{year}12312359"
        year_target = get_target_papers_per_year()
        year_count = 0
        st.write(f"Searching {year}...")
        for search_query in search_queries[:5]:
            if year_count >= year_target:
                break
            full_query = f"cat:{primary_category} AND {search_query} AND submittedDate:[{start_date} TO {end_date}]"
            results, error = fetch_with_retry(full_query, max_retries=2, base_delay=6, max_results=120, page_size=40)
            if error:
                continue
            for result in results or []:
                if year_count >= year_target:
                    break
                paper_key = result.entry_id or result.title
                if paper_key in papers_found or result.published.year != year:
                    continue
                relevance_score = calculate_paper_relevance(result, user_topic, analysis)
                if relevance_score < MIN_RELEVANCE_SCORE:
                    continue
                all_papers.append(create_paper_dict(result, user_topic, primary_category, search_query, relevance_score))
                papers_found.add(paper_key)
                year_count += 1
            time.sleep(1)
        st.write(f"Year {year}: collected {year_count} papers")
        progress.progress((idx + 1) / len(years))
    progress.empty()
    if not all_papers:
        return pd.DataFrame()
    df = ensure_core_paper_columns(enforce_analysis_year_window(pd.DataFrame(all_papers)))
    save_papers_to_cache(user_topic, df)
    return df

