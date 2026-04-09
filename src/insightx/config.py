from __future__ import annotations

import os
from pathlib import Path

import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BASE_DIR

CACHE_DB_PATH = APP_DIR / "paper_cache.db"
ARTIFACT_CACHE_DIR = APP_DIR / "analysis_cache"
BUILDER_DB = APP_DIR / "corpus_builder.db"

ANALYSIS_START_YEAR = 2020
ANALYSIS_END_YEAR = 2026
FORECAST_START_YEAR = 2026
FORECAST_END_YEAR = 2028
TARGET_PAPERS_PER_YEAR = 1000
MAX_PAPERS_PER_YEAR = 1200
MIN_RELEVANCE_SCORE = 6
RAW_FETCH_MULTIPLIER = 3
RAW_FETCH_CAP_PER_YEAR = 4000
ANALYSIS_CACHE_VERSION = "v2_topic_split"
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

ARXIV_CATEGORIES = {
    "cs.AI": "Artificial Intelligence",
    "cs.LG": "Machine Learning",
    "cs.CL": "Computation and Language",
    "cs.CV": "Computer Vision",
    "cs.NE": "Neural and Evolutionary Computing",
    "cs.RO": "Robotics",
    "cs.MA": "Multiagent Systems",
    "cs.DC": "Distributed, Parallel, and Cluster Computing",
    "cs.DB": "Databases",
    "cs.IR": "Information Retrieval",
    "cs.SE": "Software Engineering",
    "cs.SY": "Systems and Control",
    "cs.HC": "Human-Computer Interaction",
    "cs.CR": "Cryptography and Security",
    "cs.DS": "Data Structures and Algorithms",
    "cs.IT": "Information Theory",
    "cs.LO": "Logic in Computer Science",
    "cs.NI": "Networking and Internet Architecture",
    "cs.PL": "Programming Languages",
    "cs.AR": "Hardware Architecture",
    "cs.CE": "Computational Engineering, Finance, and Science",
    "cs.CG": "Computational Geometry",
    "cs.GT": "Computer Science and Game Theory",
    "cs.SI": "Social and Information Networks",
    "math.OC": "Optimization and Control",
    "math.ST": "Statistics Theory",
    "math.NA": "Numerical Analysis",
    "math.PR": "Probability",
    "stat.ML": "Machine Learning",
    "stat.TH": "Statistics Theory",
    "stat.AP": "Applications",
    "stat.CO": "Computation",
    "physics.comp-ph": "Computational Physics",
    "physics.data-an": "Data Analysis, Statistics and Probability",
    "physics.soc-ph": "Physics and Society",
    "q-bio.QM": "Quantitative Methods",
    "q-fin.CP": "Computational Finance",
    "eess.AS": "Audio and Speech Processing",
    "eess.IV": "Image and Video Processing",
    "eess.SP": "Signal Processing",
}


def get_env_groq_key() -> str:
    return (
        st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    ) or os.getenv("GROQ_API_KEY", "")


def init_session_state() -> None:
    defaults = {
        "papers": None,
        "current_topic": None,
        "topic_analysis": None,
        "search_queries": None,
        "lda_model": None,
        "bertopic_model": None,
        "dictionary": None,
        "analysis_history": [],
        "show_advanced": False,
        "recent_analysis_days": 0,
        "target_papers_per_year": TARGET_PAPERS_PER_YEAR,
        "max_papers_per_year": MAX_PAPERS_PER_YEAR,
        "forecast_granularity": "Quarterly",
        "analysis_start_year": ANALYSIS_START_YEAR,
        "analysis_end_year": ANALYSIS_END_YEAR,
        "forecast_start_year": FORECAST_START_YEAR,
        "forecast_end_year": FORECAST_END_YEAR,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_analysis_start_year() -> int:
    return int(st.session_state.get("analysis_start_year", ANALYSIS_START_YEAR))


def get_analysis_end_year() -> int:
    return int(st.session_state.get("analysis_end_year", ANALYSIS_END_YEAR))


def get_analysis_year_range() -> list[int]:
    return list(range(get_analysis_start_year(), get_analysis_end_year() + 1))


def get_forecast_start_year() -> int:
    return FORECAST_START_YEAR


def get_forecast_end_year() -> int:
    return FORECAST_END_YEAR


def get_target_papers_per_year() -> int:
    return int(st.session_state.get("target_papers_per_year", TARGET_PAPERS_PER_YEAR))


def get_max_papers_per_year() -> int:
    target = get_target_papers_per_year()
    return int(st.session_state.get("max_papers_per_year", max(int(target * 1.2), target)))


def get_raw_fetch_target_per_year() -> int:
    target = get_target_papers_per_year()
    return int(min(max(target * RAW_FETCH_MULTIPLIER, get_max_papers_per_year()), RAW_FETCH_CAP_PER_YEAR))


def get_forecast_granularity() -> str:
    return str(st.session_state.get("forecast_granularity", "Quarterly"))


def get_forecast_freq_code() -> str:
    return {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}.get(get_forecast_granularity(), "Q")


def normalize_topic_key(topic: str) -> str:
    if not topic:
        return ""
    return " ".join(topic.strip().lower().split())


def get_match_score_help_text() -> str:
    return (
        "Match Score is an internal ranking score used to decide how closely each paper fits "
        "your topic. It is not a 10-point rating, so values above 10 are normal."
    )
