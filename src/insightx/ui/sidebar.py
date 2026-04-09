from __future__ import annotations

from typing import Any, Dict, List, Tuple

import streamlit as st

from src.insightx.config import ARXIV_CATEGORIES
from src.insightx.services.paper_fetcher import test_arxiv_connection
from src.insightx.services.topic_analysis import analyze_any_tech_topic, generate_optimized_search_queries


def display_topic_analysis(analysis: Dict[str, Any], search_queries: List[str]):
    with st.sidebar.expander("Topic Analysis Results", expanded=True):
        st.write(f"**Type:** {analysis.get('topic_type', 'niche').title()}")
        category = analysis.get("primary_arxiv_category", "cs.AI")
        st.write(f"**Primary Category:** `{category}` - {ARXIV_CATEGORIES.get(category, category)}")
        st.write("**Core Keywords:**")
        for kw in analysis.get("core_keywords", [])[:5]:
            st.write(f"- `{kw}`")
    with st.sidebar.expander("Search Strategy", expanded=True):
        st.write(analysis.get("search_strategy", "No strategy generated"))
        for idx, query in enumerate(search_queries[:5], start=1):
            st.write(f"{idx}. `{query}`")


def render_topic_input_section() -> Tuple[str | None, Dict[str, Any] | None, List[str] | None]:
    st.sidebar.header("Choose a Topic")
    if st.sidebar.button("Test arXiv Connection"):
        success, message = test_arxiv_connection()
        if success:
            st.sidebar.success(f"API working: {message}")
        else:
            st.sidebar.error(f"API error: {message}")

    user_topic = st.sidebar.text_input(
        "What topic do you want to analyze?",
        placeholder="e.g., Agentic AI, LoRA fine-tuning, NeRF, Graph Neural Networks",
        key="topic_input",
    )
    example_topics = [
        "Select an example...",
        "Agentic AI",
        "LoRA Fine-tuning",
        "Neural Radiance Fields (NeRF)",
        "Graph Neural Networks",
        "Federated Learning",
        "Vision Transformers",
        "Diffusion Models",
        "Large Language Models",
    ]
    selected_example = st.sidebar.selectbox("Or try an example:", example_topics)
    if selected_example != "Select an example...":
        user_topic = selected_example
        st.session_state.topic_input = selected_example

    year_window = st.sidebar.slider(
        "Paper year range",
        min_value=1990,
        max_value=2026,
        value=(st.session_state.analysis_start_year, st.session_state.analysis_end_year),
    )
    st.session_state.analysis_start_year = int(year_window[0])
    st.session_state.analysis_end_year = int(year_window[1])

    if not user_topic:
        st.sidebar.info("Enter a topic to begin analysis.")
        return None, None, None

    if st.sidebar.button("Analyze This Topic", type="primary", use_container_width=True):
        with st.spinner(f"Analyzing '{user_topic}'..."):
            topic_analysis = analyze_any_tech_topic(user_topic)
            search_queries = generate_optimized_search_queries(user_topic, topic_analysis)
            st.session_state.topic_analysis = topic_analysis
            st.session_state.current_topic = user_topic
            st.session_state.search_queries = search_queries
            st.session_state.papers = None
            if user_topic not in st.session_state.analysis_history:
                st.session_state.analysis_history.append(user_topic)
                st.session_state.analysis_history = st.session_state.analysis_history[-5:]

    if st.session_state.topic_analysis and st.session_state.current_topic == user_topic:
        display_topic_analysis(st.session_state.topic_analysis, st.session_state.search_queries)

    return user_topic, st.session_state.topic_analysis, st.session_state.search_queries
