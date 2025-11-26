# scoring.py (enhanced heuristics)
from typing import Dict, List, Tuple
import re

PHQ9_QUESTIONS = [f"PHQ9_Q{i}" for i in range(1,10)]
GAD7_QUESTIONS = [f"GAD7_Q{i}" for i in range(1,8)]

def score_phq9_from_dict(answers: Dict[str,int]) -> Dict:
    s = 0
    missing = []
    for q in PHQ9_QUESTIONS:
        if q in answers:
            try:
                s += int(answers[q])
            except Exception:
                missing.append(q)
        else:
            missing.append(q)
    level = _phq9_level(s)
    return {"total": s, "level": level, "missing": missing}

def _phq9_level(total: int) -> str:
    if total >= 20:
        return "severe"
    if total >= 15:
        return "moderately_severe"
    if total >= 10:
        return "moderate"
    if total >= 5:
        return "mild"
    return "minimal"

def score_gad7_from_dict(answers: Dict[str,int]) -> Dict:
    s = 0
    missing = []
    for q in GAD7_QUESTIONS:
        if q in answers:
            try:
                s += int(answers[q])
            except Exception:
                missing.append(q)
        else:
            missing.append(q)
    level = _gad7_level(s)
    return {"total": s, "level": level, "missing": missing}

def _gad7_level(total: int) -> str:
    if total >= 15:
        return "severe"
    if total >= 10:
        return "moderate"
    if total >= 5:
        return "mild"
    return "minimal"

def detect_questionnaire_from_record(record: dict) -> Tuple[dict, dict]:
    phq = {}
    gad = {}
    # direct keys detection (case-insensitive)
    for k, v in record.items():
        if isinstance(k, str):
            kn = k.strip().upper()
            if kn in [q.upper() for q in PHQ9_QUESTIONS]:
                phq[k] = v
            if kn in [q.upper() for q in GAD7_QUESTIONS]:
                gad[k] = v
    # parse common textual patterns
    for k in record:
        val = record.get(k) or ""
        if not isinstance(val, str):
            continue
        txt = val.strip()
        # pattern: 'PHQ9: 0,1,2,0,1,0,1,0,0' or 'PHQ-9 012010100' or 'PHQ9 0 1 2 0 1 0 1 0 0'
        m = re.search(r"PHQ\s*-?9\s*[:：]?\s*([0-3][,，\s\-]*){8,}\d", txt, re.IGNORECASE)
        if m:
            nums = re.findall(r"[0-3]", txt)
            for i,n in enumerate(nums[:9]):
                phq[f"PHQ9_Q{i+1}"] = int(n)
        # compact digits e.g., 'PHQ9:012010100'
        m2 = re.search(r"PHQ\s*-?9\s*[:：]?\s*([0-3]{9})", txt, re.IGNORECASE)
        if m2:
            digits = list(m2.group(1))
            for i,d in enumerate(digits):
                phq[f"PHQ9_Q{i+1}"] = int(d)
        # GAD7 patterns
        m3 = re.search(r"GAD\s*-?7\s*[:：]?\s*([0-3][,，\s\-]*){6,}\d", txt, re.IGNORECASE)
        if m3:
            nums = re.findall(r"[0-3]", txt)
            for i,n in enumerate(nums[:7]):
                gad[f"GAD7_Q{i+1}"] = int(n)
        m4 = re.search(r"GAD\s*-?7\s*[:：]?\s*([0-3]{7})", txt, re.IGNORECASE)
        if m4:
            digits = list(m4.group(1))
            for i,d in enumerate(digits):
                gad[f"GAD7_Q{i+1}"] = int(d)
        # free text like 'PHQ9答案: 每题分别为0 1 2 0 1 0 1 0 0'
        # 修复第97行的正则表达式：将 [^]*? 改为 .*?
        m5 = re.search(r"PHQ\s*-?9.*?(?:答案|回答|:)?\s*([0-3][\s,，]*){8,}\d", txt, re.IGNORECASE)
        if m5:
            nums = re.findall(r"[0-3]", txt)
            for i,n in enumerate(nums[:9]):
                phq[f"PHQ9_Q{i+1}"] = int(n)
    return phq, gad