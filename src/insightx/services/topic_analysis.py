from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.insightx.clients.groq_client import generate_with_groq
from src.insightx.config import ARXIV_CATEGORIES


def get_best_arxiv_category(topic_analysis: Dict[str, Any]) -> str:
    primary = topic_analysis.get("primary_arxiv_category", "")
    if primary in ARXIV_CATEGORIES:
        return primary
    keywords = topic_analysis.get("core_keywords", []) + topic_analysis.get("related_keywords", [])
    topic_lower = " ".join(keywords).lower()
    category_patterns = {
        "cs.AI": ["artificial intelligence", "agentic", "reasoning"],
        "cs.LG": ["machine learning", "learning", "neural"],
        "cs.CL": ["language", "text", "nlp", "transformer"],
        "cs.CV": ["vision", "image", "video"],
        "cs.MA": ["agent", "multiagent", "autonomous agent"],
        "cs.RO": ["robot", "robotics", "manipulation"],
    }
    for category, patterns in category_patterns.items():
        if any(pattern in topic_lower for pattern in patterns):
            return category
    return "cs.AI"


def generate_fallback_for_field(field: str, user_topic: str):
    if field == "core_keywords":
        words = user_topic.split()
        return [user_topic] + words[:3] if len(words) > 1 else [user_topic]
    if field == "related_keywords":
        return [f"{user_topic} research", f"{user_topic} applications", f"{user_topic} methods"]
    if field == "exact_phrases":
        return [f'"{user_topic}"']
    if field == "search_variants":
        return [user_topic.lower(), user_topic.upper(), user_topic.title()]
    return []


def generate_fallback_topic_analysis(user_topic: str) -> Dict[str, Any]:
    topic_lower = user_topic.lower()
    analysis = {
        "topic_type": "niche",
        "primary_arxiv_category": get_best_arxiv_category({"core_keywords": [user_topic]}),
        "secondary_categories": [],
        "core_keywords": [user_topic],
        "related_keywords": [],
        "exact_phrases": [f'"{user_topic}"'],
        "search_variants": [user_topic, user_topic.replace("-", " "), user_topic.replace(" ", "-")],
        "common_abbreviations": [],
        "excluded_terms": [],
        "search_strategy": f"Search for exact matches of '{user_topic}' and related technical terms",
        "estimated_paper_volume": "low" if len(user_topic.split()) > 2 else "medium",
        "key_researchers_or_labs": [],
        "related_technologies": [],
    }
    if "robot" in topic_lower:
        analysis["related_keywords"].extend(["robotics", "autonomous systems", "control"])
        analysis["primary_arxiv_category"] = "cs.RO"
    elif "vision" in topic_lower or "image" in topic_lower:
        analysis["related_keywords"].extend(["computer vision", "image processing", "visual recognition"])
        analysis["primary_arxiv_category"] = "cs.CV"
    elif "language" in topic_lower or "llm" in topic_lower or "text" in topic_lower:
        analysis["related_keywords"].extend(["natural language processing", "language models", "transformers"])
        analysis["primary_arxiv_category"] = "cs.CL"
    else:
        analysis["related_keywords"].extend(["machine learning", "artificial intelligence", user_topic])
    return analysis


def analyze_any_tech_topic(user_topic: str) -> Dict[str, Any]:
    user_topic = user_topic.strip()
    prompt = f"""
    Analyze the technology research topic: "{user_topic}"

    Provide valid JSON with:
    {{
        "topic_type": "established/emerging/niche/concept/framework/algorithm",
        "primary_arxiv_category": "specific category from cs.*, stat.*, math.*, etc.",
        "secondary_categories": ["category2", "category3"],
        "core_keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
        "related_keywords": ["related1", "related2", "related3", "related4", "related5"],
        "exact_phrases": ["exact phrase 1", "exact phrase 2", "exact phrase 3"],
        "search_variants": ["variant1", "variant2", "variant3"],
        "common_abbreviations": ["abbr1", "abbr2"],
        "excluded_terms": ["term1", "term2"],
        "search_strategy": "detailed strategy for finding papers on this exact topic",
        "estimated_paper_volume": "low/medium/high",
        "key_researchers_or_labs": ["name1", "name2"],
        "related_technologies": ["tech1", "tech2", "tech3"]
    }}
    """
    response = generate_with_groq(
        prompt,
        system_message="You are an expert at arXiv taxonomy and academic search strategies. Return valid JSON only.",
        max_tokens=1200,
        temperature=0.3,
    )
    if not response:
        return generate_fallback_topic_analysis(user_topic)
    try:
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if not json_match:
            return generate_fallback_topic_analysis(user_topic)
        analysis = json.loads(json_match.group())
        for field in ["core_keywords", "related_keywords", "exact_phrases", "search_variants"]:
            if field not in analysis or not analysis[field]:
                analysis[field] = generate_fallback_for_field(field, user_topic)
        if analysis.get("primary_arxiv_category") not in ARXIV_CATEGORIES:
            analysis["primary_arxiv_category"] = get_best_arxiv_category(analysis)
        return analysis
    except Exception:
        return generate_fallback_topic_analysis(user_topic)


def generate_optimized_search_queries(user_topic: str, analysis: Dict[str, Any]) -> List[str]:
    queries: List[str] = []
    for phrase in analysis.get("exact_phrases", [])[:3]:
        cleaned = str(phrase).strip().strip('"')
        queries.append(f'abs:"{cleaned}"')
    core_keywords = analysis.get("core_keywords", [user_topic])[:4]
    for keyword in core_keywords[:3]:
        queries.append(f'abs:"{keyword}"')
    if len(core_keywords) >= 2:
        queries.append(f'abs:{core_keywords[0]} AND abs:{core_keywords[1]}')
    for variant in analysis.get("search_variants", [])[:2]:
        queries.append(f'abs:"{variant}"')
    queries.append(f'ti:"{user_topic}"')
    seen = set()
    unique_queries = []
    for query in queries:
        if query not in seen:
            unique_queries.append(query)
            seen.add(query)
    return unique_queries[:10]
