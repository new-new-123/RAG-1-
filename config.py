# config.py
import os

# === 基础路径配置 ===
BASE_DIR = os.path.dirname(__file__)
DOCS_PATH = os.path.join(BASE_DIR, "sample_docs")
LEDGER_PATH = os.path.join(BASE_DIR, "sample_ledger.xlsx")
VECTOR_DB_PATH = os.path.join(BASE_DIR, "vector_store")
FIELD_MAP_PATH = os.path.join(BASE_DIR, "field_map.json")

# === 模型配置 ===
LLM_API_KEY = "sk-0d85de7b813843ce9341231d2cf804de"  # ⚠️ 请替换为你的 API Key 或本地服务配置

# === 评分标准（可调整） ===
SCORE_THRESHOLDS = {
    "high": 0.70,
    "medium": 0.50
}

RISK_LEVEL = {
    "high": {"systolic": 160, "phq9": 15},
    "medium": {"systolic": 140, "phq9": 10}
}
