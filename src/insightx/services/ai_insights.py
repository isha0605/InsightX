from __future__ import annotations

import pandas as pd

from src.insightx.clients.groq_client import generate_with_groq
from src.insightx.config import FORECAST_END_YEAR, FORECAST_START_YEAR, get_analysis_end_year, get_analysis_start_year


def generate_research_gaps(domain, papers_data, future_scopes):
    prompt = f"""
    Research Topic: {domain}

    Based on analysis of {len(papers_data)} papers and their future work sections:
    {chr(10).join([str(scope)[:300] for scope in future_scopes[:8]])}

    Please provide:
    1. Major research gaps and open challenges
    2. Underexplored application areas
    3. Technical challenges needing solutions
    4. Interdisciplinary opportunities
    5. High-impact research directions for {FORECAST_START_YEAR}-{FORECAST_END_YEAR}
    """
    return generate_with_groq(
        prompt,
        system_message="You are an expert research strategist skilled at identifying gaps and opportunities in academic literature.",
        max_tokens=1000,
        temperature=0.5,
    )


def analyze_topic_trends(domain, topic_evolution_data):
    body = topic_evolution_data.head(40).to_string(index=False) if isinstance(topic_evolution_data, pd.DataFrame) else str(topic_evolution_data)[:3000]
    prompt = f"""
    Research Topic: {domain}

    Analyze the following topic evolution data from {get_analysis_start_year()}-{get_analysis_end_year()}.
    Use {FORECAST_START_YEAR}-{FORECAST_END_YEAR} only for forward-looking discussion.

    {body}
    """
    return generate_with_groq(
        prompt,
        system_message="You are a research trend analyst with expertise in academic literature.",
        max_tokens=800,
        temperature=0.5,
    )
