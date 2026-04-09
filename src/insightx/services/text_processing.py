from __future__ import annotations

import string

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    try:
        words = word_tokenize(text)
    except Exception:
        words = text.split()
    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
    stop_words.update({"algorithm", "method", "problem", "model", "data", "result", "approach", "paper"})
    words = [word for word in words if word not in stop_words and len(word) > 2]
    try:
        lemmatizer = WordNetLemmatizer()
        words = [lemmatizer.lemmatize(word) for word in words]
    except Exception:
        pass
    return " ".join(words)

