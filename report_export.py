# report_export.py
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any, List

BASE = Path(__file__).parent

DEFAULT_TEMPLATE_COLS = [
    'record_id','patient_id','date','age','sex','summary','recommendations','phq9_total','phq9_level','gad7_total','gad7_level'
]

def build_report_from_analysis(analysis_list: List[Dict], out_path: str):
    """analysis_list: list of dicts for each record with keys matching DEFAULT_TEMPLATE_COLS or extra metadata"""
    df = pd.DataFrame(analysis_list)
    # ensure columns present
    for c in DEFAULT_TEMPLATE_COLS:
        if c not in df.columns:
            df[c] = ''
    df = df[DEFAULT_TEMPLATE_COLS]
    df.to_excel(out_path, index=False)
    return out_path

def make_record_analysis(record: Dict, phq_result: Dict=None, gad_result: Dict=None, recommendations: List[str]=None, summary: str=''):
    return {
        'record_id': record.get('record_id'),
        'patient_id': record.get('patient_id'),
        'date': record.get('date'),
        'age': record.get('age'),
        'sex': record.get('sex'),
        'summary': summary,
        'recommendations': '; '.join(recommendations or []),
        'phq9_total': phq_result.get('total') if phq_result else '',
        'phq9_level': phq_result.get('level') if phq_result else '',
        'gad7_total': gad_result.get('total') if gad_result else '',
        'gad7_level': gad_result.get('level') if gad_result else ''
    }
