#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File    : auth_manager.py
@Author  : Benkang Cao
@Date    : 2025-08-15
@Desc    : Authentication and session management module.
@License : MIT
"""
import os, json
import argparse
import subprocess
from transformers import AutoModelForCausalLM, AutoTokenizer
def get_git_root():
    try:
        root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], stderr=subprocess.DEVNULL)
        return root.decode('utf-8').strip()
    except subprocess.CalledProcessError:
        return None

git_root: str = get_git_root()
def load_model_map(path="model_map.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def download_model(model_name: str, base_dir: str = "model/base_model", quantized: bool = True):
    model_map = load_model_map()
    if model_name not in model_map:
        raise ValueError(f"❌ 模型 '{model_name}' 不在映射表中，请先运行 sync_model_map.py 更新列表")
    model_id = model_map[model_name]
    save_path = os.path.join(git_root + base_dir, model_name)
    os.makedirs(save_path, exist_ok=True)

    print(f"📦 下载模型: {model_id}")
    print(f"📁 存储路径: {save_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=save_path)

    if quantized:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            load_in_4bit=True,
            cache_dir=save_path
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            cache_dir=save_path
        )

    print("✅ 下载完成")
    return model, tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 Hugging Face 模型")
    parser.add_argument("--model_name", type=str, required=True, help="模型名称（如 Yi-6B-Chat-4bits）")
    parser.add_argument("--base_dir", type=str, default=f"{git_root}/model/base_model", help="存储目录")
    parser.add_argument("--no_quant", action="store_true", help="关闭 4-bit 量化")

    args = parser.parse_args()
    download_model(args.model_name, args.base_dir, not args.no_quant)