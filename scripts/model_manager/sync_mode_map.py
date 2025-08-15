#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    : auth_manager.py
@Author  : Benkang Cao
@Date    : 2025-08-15
@Desc    : Authentication and session management module.
@License : MIT
"""
import requests, json

KEYWORDS = ["Yi", "Mistral", "Gemma", "DeepSeek", "Chat"]
HUGGINGFACE_API = "https://huggingface.co/api/models"

def fetch_models():
    response = requests.get(HUGGINGFACE_API)
    response.raise_for_status()
    return response.json()

def filter_models(models):
    filtered = {}
    for m in models:
        name = m.get("id", "")
        for kw in KEYWORDS:
            if kw.lower() in name.lower():
                short_name = name.split("/")[-1]
                filtered[short_name] = name
                break
    return filtered

def save_model_map(model_map, path="model_map.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model_map, f, indent=2, ensure_ascii=False)

def main():
    models = fetch_models()
    filtered = filter_models(models)
    save_model_map(filtered)

if __name__ == "__main__":
    main()
