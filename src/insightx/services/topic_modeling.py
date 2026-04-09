from __future__ import annotations

from typing import Dict, List

import pandas as pd
from gensim import corpora
from gensim.models import LdaModel

from src.insightx.services.text_processing import clean_text


def extract_topic_keywords(lda_model, dictionary, num_topics, num_words=10):
    topic_keywords = []
    for i in range(num_topics):
        topic_terms = lda_model.get_topic_terms(i, num_words)
        topic_keywords.append([dictionary[term_id] for term_id, _ in topic_terms])
    return topic_keywords


def generate_topic_names(topic_keywords: List[List[str]]) -> Dict[int, str]:
    names = {}
    for idx, keywords in enumerate(topic_keywords):
        names[idx] = "Research Area: " + " ".join(word.title() for word in keywords[:3]) if keywords else f"Topic {idx + 1}"
    return names


def perform_lda_topic_modeling(df: pd.DataFrame):
    abstracts = [clean_text(text) for text in df["abstract"].tolist() if isinstance(text, str)]
    abstracts = [text for text in abstracts if text.strip()]
    if len(abstracts) < 20:
        return df, None, None
    tokenized_texts = [text.split() for text in abstracts]
    dictionary = corpora.Dictionary(tokenized_texts)
    dictionary.filter_extremes(no_below=2, no_above=0.8)
    corpus = [dictionary.doc2bow(text) for text in tokenized_texts]
    num_topics = min(8, max(3, len(tokenized_texts) // 75))
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=15,
        random_state=42,
        alpha="auto",
        eta="auto",
    )
    dominant_topics = []
    for doc_bow in corpus:
        dominant_topics.append(max(lda_model.get_document_topics(doc_bow), key=lambda x: x[1])[0])
    working_df = df.iloc[:len(dominant_topics)].copy()
    working_df["LDA_Topic_ID"] = dominant_topics
    topic_keywords = extract_topic_keywords(lda_model, dictionary, num_topics, num_words=6)
    topic_names = generate_topic_names(topic_keywords)
    working_df["Dominant_Topic_Name"] = working_df["LDA_Topic_ID"].map(topic_names)
    return working_df, lda_model, dictionary

