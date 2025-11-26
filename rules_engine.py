# rules_engine.py
# Enhanced rule engine: supports loading/saving rules from CSV/JSON and runtime override.
import json, csv, os
from typing import List, Dict

DEFAULT_RULES = [
    {"id":"r_smoking_lungct","cond": {"history_contains":"吸烟"}, "recommend":"低剂量胸部CT筛查 (考虑年龄与包年数)", "contraindication": []},
    {"id":"r_pregnancy_ct","cond": {"meta_contains":{"pregnant":True}}, "recommend":"CT 较慎重，若非必要请使用超声或 MRI","contraindication": ["低剂量CT"]},
    {"id":"r_hypertension_bp","cond": {"vitals_systolic_gte":160}, "recommend":"高度高血压：建议急诊评估或调整降压药物治疗并短期随访","contraindication": []}
]

RULES_PATH_JSON = os.path.join(os.path.dirname(__file__), 'rules.json')
RULES_PATH_CSV = os.path.join(os.path.dirname(__file__), 'rules.csv')

def load_rules() -> List[Dict]:
    # Priority: rules.json -> rules.csv -> DEFAULT_RULES
    if os.path.exists(RULES_PATH_JSON):
        try:
            with open(RULES_PATH_JSON, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    if os.path.exists(RULES_PATH_CSV):
        try:
            rules = []
            import csv as _csv
            with open(RULES_PATH_CSV, 'r', encoding='utf-8') as f:
                reader = _csv.DictReader(f)
                for r in reader:
                    # parse cond/recommend/contraindication fields stored as JSON strings
                    cond = json.loads(r.get('cond','{}')) if r.get('cond') else {}
                    rec = r.get('recommend','')
                    contra = json.loads(r.get('contraindication','[]')) if r.get('contraindication') else []
                    rules.append({'id': r.get('id',''), 'cond': cond, 'recommend': rec, 'contraindication': contra})
            return rules
        except Exception:
            pass
    return DEFAULT_RULES

def save_rules_to_json(rules: List[Dict]):
    with open(RULES_PATH_JSON, 'w', encoding='utf-8') as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
    return RULES_PATH_JSON

def save_rules_to_csv(rules: List[Dict]):
    import csv as _csv
    keys = ['id','cond','recommend','contraindication']
    with open(RULES_PATH_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = _csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rules:
            writer.writerow({'id': r.get('id',''), 'cond': json.dumps(r.get('cond',{}), ensure_ascii=False), 'recommend': r.get('recommend',''), 'contraindication': json.dumps(r.get('contraindication',[]), ensure_ascii=False)})
    return RULES_PATH_CSV

def evaluate_rules(record: Dict, rules: List[Dict]=None) -> Dict:
    if rules is None:
        rules = load_rules()
    recs = []
    flags = []
    
    # 改进的vitals字段解析
    history = str(record.get('history','') or '')
    notes = str(record.get('notes','') or '')
    vitals = record.get('vitals', '')
    systolic = None
    
    try:
        # 处理vitals字段 - 多种可能的格式
        if isinstance(vitals, str):
            # 尝试解析类似 "['bp':'132/81','hr':62]" 的格式
            import re
            # 提取血压值
            bp_match = re.search(r"'bp'\s*:\s*'([^']*)'", vitals)
            if bp_match:
                bp_str = bp_match.group(1)
                if '/' in bp_str:
                    systolic = int(bp_str.split('/')[0])
            # 如果没有找到，尝试其他格式
            if systolic is None and '/' in vitals:
                # 直接在整个字符串中查找血压格式
                bp_match = re.search(r'(\d+)\s*/\s*(\d+)', vitals)
                if bp_match:
                    systolic = int(bp_match.group(1))
        elif isinstance(vitals, dict):
            bp = vitals.get('bp','')
            if '/' in str(bp):
                systolic = int(str(bp).split('/')[0])
    except Exception as e:
        print(f"解析血压失败: {e}")
        systolic = None

    # 其余规则评估逻辑保持不变...

    for r in rules:
        cond = r.get('cond',{})
        match = True
        if 'history_contains' in cond:
            if cond['history_contains'] not in history:
                match = False
        if 'vitals_systolic_gte' in cond:
            if systolic is None or systolic < cond['vitals_systolic_gte']:
                match = False
        if 'meta_contains' in cond:
            for k,v in cond['meta_contains'].items():
                if record.get(k) != v:
                    match = False
        if match:
            recs.append(r.get('recommend'))
            if r.get('contraindication'):
                flags.extend(r.get('contraindication'))
    return {'recommendations': recs, 'contraindications': flags}
