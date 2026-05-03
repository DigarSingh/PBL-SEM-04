from __future__ import annotations

import os
import time
from typing import Dict, List

import requests

NEWS_API_URL = "https://newsapi.org/v2/everything"
DEFAULT_PAGE_SIZE = 12

_CACHE: Dict[str, object] = {
    "expires_at": 0.0,
    "items": [],
}


def _dedupe_by_url(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    seen = set()
    output: List[Dict[str, object]] = []
    for item in items:
        url = item.get("link")
        if not url or url in seen:
            continue
        seen.add(url)
        output.append(item)
    return output


def fetch_india_crime_news(force_refresh: bool = False) -> List[Dict[str, object]]:
    api_key = os.getenv("NEWS_API_KEY", "").strip()
    ttl = int(os.getenv("NEWS_CACHE_TTL_SECONDS", "900"))

    if not api_key:
        return []

    now = time.time()
    if not force_refresh and now < float(_CACHE["expires_at"]):
        return list(_CACHE["items"])

    queries = [
        ("crime India", "en"),
        ("भारत अपराध", "hi"),
    ]

    all_items: List[Dict[str, object]] = []

    for query, language in queries:
        params = {
            "q": query,
            "sortBy": "publishedAt",
            "pageSize": DEFAULT_PAGE_SIZE,
            "language": language,
            "apiKey": api_key,
        }

        try:
            response = requests.get(NEWS_API_URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()

            for article in payload.get("articles", []):
                all_items.append(
                    {
                        "title": article.get("title"),
                        "summary": article.get("description"),
                        "source": (article.get("source") or {}).get("name"),
                        "link": article.get("url"),
                        "published": article.get("publishedAt"),
                    }
                )
        except Exception as e:
            print(f"Error fetching {language} news: {e}")

    merged = _dedupe_by_url(all_items)
    _CACHE["items"] = merged
    _CACHE["expires_at"] = now + max(ttl, 60)
    return merged
