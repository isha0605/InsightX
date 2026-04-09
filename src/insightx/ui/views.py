from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from src.insightx.clients.groq_client import setup_groq_client
from src.insightx.config import FORECAST_END_YEAR, FORECAST_START_YEAR, get_analysis_end_year, get_analysis_start_year, get_match_score_help_text
from src.insightx.data.cache import enforce_analysis_year_window, ensure_core_paper_columns
from src.insightx.services.ai_insights import analyze_topic_trends, generate_research_gaps
from src.insightx.services.topic_modeling import perform_lda_topic_modeling


def create_topic_distribution_table(df: pd.DataFrame):
    if "Dominant_Topic_Name" not in df.columns:
        return None, None
    topic_counts = df["Dominant_Topic_Name"].value_counts()
    total_papers = len(df)
    summary_df = pd.DataFrame(
        {
            "Research Area": topic_counts.index,
            "Number of Papers": topic_counts.values,
            "Percentage (%)": [f"{(count / total_papers) * 100:.1f}%" for count in topic_counts.values],
        }
    )
    fig = go.Figure(
        data=[go.Table(header=dict(values=list(summary_df.columns), fill_color="#2E86AB", font=dict(color="white")), cells=dict(values=[summary_df[col] for col in summary_df.columns]))]
    )
    fig.update_layout(title="Research Areas Distribution")
    return fig, summary_df


def create_topic_evolution_heatmap(df: pd.DataFrame):
    if "Dominant_Topic_Name" not in df.columns:
        return None
    top_topics = df["Dominant_Topic_Name"].value_counts().head(10).index
    heatmap_data = df[df["Dominant_Topic_Name"].isin(top_topics)].groupby(["year", "Dominant_Topic_Name"]).size().unstack(fill_value=0)
    heatmap_percentage = heatmap_data.div(heatmap_data.sum(axis=1), axis=0) * 100
    return px.imshow(
        heatmap_percentage.T,
        labels=dict(x="Year", y="Research Area", color="Percentage (%)"),
        x=heatmap_percentage.index,
        y=heatmap_percentage.columns,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Research Area Popularity Over Time (%)",
    )


def create_future_scope_analysis(df: pd.DataFrame):
    if "Dominant_Topic_Name" not in df.columns:
        return None, None
    top_topics = df["Dominant_Topic_Name"].value_counts().head(8).index
    future_scope_by_topic = df[df["Dominant_Topic_Name"].isin(top_topics)].groupby("Dominant_Topic_Name").apply(lambda x: x["future_scope"].notna().sum()).reset_index(name="future_scope_count")
    total_by_topic = df[df["Dominant_Topic_Name"].isin(top_topics)]["Dominant_Topic_Name"].value_counts().reset_index()
    total_by_topic.columns = ["Dominant_Topic_Name", "total_papers"]
    analysis_df = pd.merge(future_scope_by_topic, total_by_topic, on="Dominant_Topic_Name")
    analysis_df["future_scope_percentage"] = (analysis_df["future_scope_count"] / analysis_df["total_papers"]) * 100
    fig = px.bar(analysis_df, x="Dominant_Topic_Name", y="future_scope_percentage", title="Future Research Directions by Area", text=analysis_df["future_scope_percentage"].map(lambda x: f"{x:.1f}%"), color="future_scope_percentage")
    return fig, analysis_df


def create_topic_wordclouds(lda_model, dictionary, num_words=20):
    if lda_model is None or dictionary is None:
        return None
    figs = []
    for i in range(lda_model.num_topics):
        topic_terms = lda_model.get_topic_terms(i, num_words)
        keywords = [dictionary[term_id] for term_id, _ in topic_terms]
        word_freq = {word: len(keywords) - idx for idx, word in enumerate(keywords)}
        try:
            wordcloud = WordCloud(width=400, height=300, background_color="white", colormap="viridis").generate_from_frequencies(word_freq)
            fig = px.imshow(wordcloud.to_array(), title=f"Topic {i + 1} Keywords")
            fig.update_layout(xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))
            figs.append(fig)
        except Exception:
            continue
    return figs


def display_sample_papers(df: pd.DataFrame):
    if "Dominant_Topic_Name" not in df.columns:
        return
    topics = df["Dominant_Topic_Name"].dropna().unique().tolist()
    if not topics:
        return
    topic_select = st.selectbox("Select Research Area to View Papers:", topics)
    topic_papers = df[df["Dominant_Topic_Name"] == topic_select].head(5)
    for _, paper in topic_papers.iterrows():
        with st.expander(paper["title"][:100]):
            st.write(f"**Published:** {paper['year']}-{paper.get('month', '01')}")
            st.write(f"**Match Score:** {paper.get('relevance_score', 0):.1f} pts")
            st.write(f"**Abstract:** {paper['abstract'][:500]}...")
            if paper.get("future_scope"):
                st.write(f"**Future Research:** {str(paper['future_scope'])[:300]}...")
            if paper.get("pdf_url"):
                st.write(f"**PDF:** [{paper['pdf_url']}]({paper['pdf_url']})")


def display_ai_insights(df: pd.DataFrame, current_topic: str):
    st.header("4. AI Research Insights")
    col1, col2 = st.columns(2)
    with col1:
        future_scopes = df[df["future_scope"].notna()]["future_scope"].tolist()[:15]
        if future_scopes:
            with st.spinner("Analyzing research gaps..."):
                research_gaps = generate_research_gaps(current_topic, df, future_scopes)
            if research_gaps:
                st.subheader("Research Opportunities")
                st.markdown(research_gaps)
    with col2:
        topic_trends = df.groupby(["year", "Dominant_Topic_Name"]).size().reset_index(name="paper_count")
        with st.spinner("Analyzing trends..."):
            trend_analysis = analyze_topic_trends(current_topic, topic_trends)
        if trend_analysis:
            st.subheader("Trend Analysis")
            st.markdown(trend_analysis)


def export_results(df: pd.DataFrame, current_topic: str):
    col1, col2 = st.columns(2)
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV File",
            data=csv,
            file_name=f"{current_topic.replace(' ', '_')}_analysis_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        summary = (
            f"Research Analysis: {current_topic}\n"
            f"Total Papers: {len(df):,}\n"
            f"Years: {df['year'].min()} - {df['year'].max()}\n"
            f"Topics: {df['Dominant_Topic_Name'].nunique() if 'Dominant_Topic_Name' in df.columns else 'N/A'}\n"
            f"Future Scope Papers: {df['future_scope'].notna().sum():,}\n"
            f"Avg. Match Score: {df['relevance_score'].mean():.1f} pts"
        )
        st.code(summary)


def display_visualizations(df: pd.DataFrame, lda_model, dictionary):
    st.header("3. Interactive Research Dashboard")
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Research Opportunities", "Key Terms", "Forecast Window"])
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            dist_table, dist_df = create_topic_distribution_table(df)
            if dist_table:
                st.plotly_chart(dist_table, use_container_width=True)
            if dist_df is not None:
                st.dataframe(dist_df, use_container_width=True)
        with col2:
            heatmap = create_topic_evolution_heatmap(df)
            if heatmap:
                st.plotly_chart(heatmap, use_container_width=True)
    with tab2:
        future_chart, future_df = create_future_scope_analysis(df)
        if future_chart:
            st.plotly_chart(future_chart, use_container_width=True)
        if future_df is not None:
            st.dataframe(future_df, use_container_width=True)
    with tab3:
        wordclouds = create_topic_wordclouds(lda_model, dictionary)
        if wordclouds:
            cols = st.columns(2)
            for idx, fig in enumerate(wordclouds[:4]):
                with cols[idx % 2]:
                    st.plotly_chart(fig, use_container_width=True)
    with tab4:
        yearly = df.groupby("year").size().reset_index(name="paper_count")
        baseline = int(yearly["paper_count"].tail(2).mean()) if not yearly.empty else 0
        forecast_df = pd.DataFrame({"year": list(range(FORECAST_START_YEAR, FORECAST_END_YEAR + 1)), "paper_count": [baseline] * (FORECAST_END_YEAR - FORECAST_START_YEAR + 1), "type": "forecast"})
        yearly["type"] = "actual"
        combined = pd.concat([yearly, forecast_df], ignore_index=True)
        fig = px.line(combined, x="year", y="paper_count", color="type", markers=True, title="Corpus Trend and Simple Forecast")
        st.plotly_chart(fig, use_container_width=True)


def display_results(df: pd.DataFrame, current_topic: str, enable_ai_features: bool):
    df = ensure_core_paper_columns(enforce_analysis_year_window(df))
    st.header(f"Research Analysis: '{current_topic}'")
    st.markdown(f"**Dataset Size:** {len(df)} papers ({get_analysis_start_year()}-{get_analysis_end_year()})")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Papers", f"{len(df):,}")
    col2.metric("Years Covered", df["year"].nunique())
    future_scope_papers = df["future_scope"].notna().sum()
    future_pct = (future_scope_papers / len(df) * 100) if len(df) else 0
    col3.metric("Papers with Future Scope", f"{future_scope_papers:,} ({future_pct:.1f}%)")
    col4.metric("Avg. Match Score", f"{df['relevance_score'].mean():.1f} pts")
    st.caption(get_match_score_help_text())
    topic_df, lda_model, dictionary = perform_lda_topic_modeling(df)
    if topic_df is None or topic_df.empty:
        st.warning("Not enough papers for topic modeling.")
        return
    display_visualizations(topic_df, lda_model, dictionary)
    st.header("2. Sample Research Papers")
    display_sample_papers(topic_df)
    if enable_ai_features and setup_groq_client():
        display_ai_insights(topic_df, current_topic)
    st.header("5. Export Results")
    export_results(topic_df, current_topic)


def display_welcome_message():
    st.info(
        """
        ## Welcome to InsightX

        InsightX is a Streamlit research analysis studio for exploring arXiv literature,
        extracting topic structure, surfacing future directions, and generating AI-assisted summaries.

        Start by entering a technology topic in the sidebar.
        """
    )
