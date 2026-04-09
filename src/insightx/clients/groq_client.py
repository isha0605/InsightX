from __future__ import annotations

import streamlit as st
from groq import Groq

from src.insightx.config import DEFAULT_GROQ_MODEL, get_env_groq_key


def setup_groq_client():
    api_key = get_env_groq_key()
    if api_key and api_key.startswith("gsk_") and len(api_key) > 20:
        return Groq(api_key=api_key)
    return None


def get_selected_model() -> str:
    return DEFAULT_GROQ_MODEL


def generate_with_groq(
    prompt: str,
    system_message: str = "You are a helpful AI assistant.",
    max_tokens: int = 1000,
    temperature: float = 0.7,
):
    client = setup_groq_client()
    if not client:
        return None

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            model=get_selected_model(),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return chat_completion.choices[0].message.content
    except Exception as exc:
        st.error(f"Error in AI generation: {exc}")
        return None
