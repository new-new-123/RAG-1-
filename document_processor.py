# document_processor.py
import json
import pandas as pd
from langchain_core.documents import Document
from config import FIELD_MAP_PATH, LEDGER_PATH

def load_field_map():
    with open(FIELD_MAP_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def load_ledger_records():
    df = pd.read_excel(LEDGER_PATH)
    return df.to_dict(orient="records")

def record_to_documents(record, field_map):
    # 确保字段存在，避免KeyError
    text_parts = []
    for k in field_map["text_fields"]:
        text_parts.append(f"{k}: {record.get(k, '')}")
    
    meta = {}
    for k in field_map["meta_fields"]:
        meta[k] = record.get(k, "")
    
    text = "\n".join(text_parts)
    return Document(page_content=text, metadata=meta)

def load_all_documents():
    field_map = load_field_map()
    records = load_ledger_records()
    docs = [record_to_documents(r, field_map) for r in records]
    return docs
