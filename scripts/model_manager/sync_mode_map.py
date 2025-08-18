#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    : model_scraper.py
@Author  : Benkang Cao
@Date    : 2025-08-18
@Desc    : Hugging Face 模型筛选与保存工具
@License : MIT
"""

import requests
import json
from typing import List, Dict, Set

KEYWORDS = ["Yi", "Mistral", "Gemma", "DeepSeek", "Chat"]
HUGGINGFACE_API = "https://huggingface.co/api/models"

def fetch_models_by_keyword(keyword: str) -> List[Dict]:
    """按关键词搜索 Hugging Face 模型"""
    response = requests.get(HUGGINGFACE_API, params={"search": keyword})
    response.raise_for_status()
    return response.json()

def merge_and_filter_models(keywords: List[str]) -> Dict[str, str]:
    """合并多个关键词搜索结果并去重"""
    seen_ids: Set[str] = set()
    model_map: Dict[str, str] = {}

    for kw in keywords:
        models = fetch_models_by_keyword(kw)
        for m in models:
            full_id = m.get("id", "")
            if full_id and full_id not in seen_ids:
                short_name = full_id.split("/")[-1]
                model_map[short_name] = full_id
                seen_ids.add(full_id)

    return model_map

def save_model_map(model_map: Dict[str, str], path: str = "model_map.json") -> None:
    """保存模型映射到 JSON 文件"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model_map, f, indent=2, ensure_ascii=False)

def main():
    model_map = merge_and_filter_models(KEYWORDS)
    save_model_map(model_map)
    print(f"✅ 共筛选出 {len(model_map)} 个模型，已保存至 model_map.json")

if __name__ == "__main__":
    main()
