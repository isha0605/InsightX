from __future__ import annotations

import streamlit as st

from src.insightx.clients.groq_client import get_selected_model, setup_groq_client
from src.insightx.config import init_session_state
from src.insightx.data.cache import clear_cache_for_topic, init_cache_db
from src.insightx.services.paper_fetcher import fetch_papers_for_any_topic
from src.insightx.ui.sidebar import render_topic_input_section
from src.insightx.ui.views import display_results, display_welcome_message


def main():
    st.set_page_config(page_title="InsightX", layout="wide")
    init_cache_db()
    init_session_state()

    user_topic, topic_analysis, search_queries = render_topic_input_section()

    st.sidebar.header("AI Features")
    client = setup_groq_client()
    if client:
        st.sidebar.success(f"Groq API connected. Using: {get_selected_model()}")
    else:
        st.sidebar.info("Groq API key not configured. AI features will fall back where possible.")

    enable_ai_features = st.sidebar.checkbox(
        "Enable AI-Powered Features",
        value=True,
        help="Use AI for topic analysis, insights, and summaries.",
    )

    if user_topic and topic_analysis and search_queries:
        if st.sidebar.button("Clear cache for this topic", use_container_width=True):
            deleted_rows = clear_cache_for_topic(user_topic)
            if deleted_rows > 0:
                st.sidebar.success(f"Cleared {deleted_rows} cached papers for '{user_topic}'.")
            else:
                st.sidebar.info(f"No cached papers found for '{user_topic}'.")
            st.session_state.papers = None

        if st.sidebar.button(f"Fetch Papers for '{user_topic[:30]}...'", type="primary", use_container_width=True):
            with st.spinner(f"Fetching papers for '{user_topic}'..."):
                st.session_state.papers = fetch_papers_for_any_topic(user_topic, topic_analysis, search_queries, use_cache=True)
                st.session_state.current_topic = user_topic

    if st.session_state.analysis_history:
        with st.sidebar.expander("Recent Topics"):
            for topic in reversed(st.session_state.analysis_history[-5:]):
                if st.button(topic, key=f"hist_{topic}"):
                    st.session_state.topic_input = topic
                    st.rerun()

    if st.session_state.papers is not None and not st.session_state.papers.empty:
        display_results(st.session_state.papers, st.session_state.current_topic, enable_ai_features)
    else:
        display_welcome_message()
