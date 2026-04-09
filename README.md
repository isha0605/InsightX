# InsightX

InsightX is a Streamlit application for topic-driven research discovery on arXiv. It helps users analyze a technical domain, fetch a paper corpus, extract topic structure, surface future-work signals, and generate AI-assisted research insights.

## Goals

- Easy local setup
- Clean, maintainable repository structure
- Secrets kept out of source code
- Reusable modules for data, services, and UI
- Runnable with:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository Structure

```text
InsightX/
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
├─ .env.example
└─ src/
   └─ insightx/
      ├─ __init__.py
      ├─ app.py
      ├─ config.py
      ├─ clients/
      │  ├─ __init__.py
      │  └─ groq_client.py
      ├─ data/
      │  ├─ __init__.py
      │  └─ cache.py
      ├─ services/
      │  ├─ __init__.py
      │  ├─ ai_insights.py
      │  ├─ paper_fetcher.py
      │  ├─ text_processing.py
      │  ├─ topic_analysis.py
      │  └─ topic_modeling.py
      └─ ui/
         ├─ __init__.py
         ├─ sidebar.py
         └─ views.py
```

## What Each Layer Owns

- `app.py`
  Root Streamlit entrypoint.

- `src/insightx/app.py`
  Application orchestration and page wiring.

- `src/insightx/config.py`
  Global settings, paths, defaults, and Streamlit session initialization.

- `src/insightx/clients/`
  External API clients such as Groq.

- `src/insightx/data/`
  Persistence and cache access.

- `src/insightx/services/`
  Core business logic: fetching, topic analysis, modeling, text cleanup, and AI insight generation.

- `src/insightx/ui/`
  Sidebar controls, dashboard sections, and result rendering.

## Setup

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure secrets

Use either environment variables or Streamlit secrets.

Environment variables:

```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
$env:GROQ_MODEL="llama-3.3-70b-versatile"
```

Or create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

## Run The App

```bash
streamlit run app.py
```

## Notes On Data Files

The app creates local cache files during use:

- `paper_cache.db`
- `analysis_cache/`

These are ignored by `.gitignore` and should not be committed.

## Security

- API keys are not stored in source code.
- Use `.env`, shell environment variables, or `.streamlit/secrets.toml`.
- Do not commit local secrets or generated cache databases.

## Recommended Next Improvements

- Add automated tests for cache, fetch, and topic-modeling flows
- Pin dependency versions for reproducible environments
- Add CI for linting and import checks
- Add a `pyproject.toml` with formatter and linter config
- Add better error handling around network failures and missing NLP resources
