# qa_system.py
import json
import re
from config import LLM_API_KEY, SCORE_THRESHOLDS

try:
    from langchain_openai import ChatOpenAI
    LL_MODEL_AVAILABLE = True
except Exception:
    LL_MODEL_AVAILABLE = False

def call_llm(prompt_text):
    if LL_MODEL_AVAILABLE and LLM_API_KEY:
        llm = ChatOpenAI(model='deepseek-chat', openai_api_key=LLM_API_KEY, base_url="https://api.deepseek.com",temperature=0.2)
        res = llm.invoke(prompt_text)
        return getattr(res, 'content', str(res))
    else:
        return None
#json数据格式化
def generate_structured_summary(question: str, context: str):
    prompt = (
        "请根据下面的资料，生成一个结构化的 JSON，"
        "总结结论、问题、建议检查、优先级、随访。\n"
        "问题: " + question + "\n"
        "资料:\n" + context + "\n"
        "请只返回有效 JSON 对象。"
    )
    res = call_llm(prompt)
    if not res:
        return None
    m = re.search(r'\{.*\}', res, re.S)
    try:
        if m:
            js = json.loads(m.group(0))
        else:
            js = json.loads(res)
        return js
    except Exception as e:
        print("解析结构化摘要 JSON 失败:", e)
        return None

def retrieve_and_answer(query, vector_store, top_k=3, history=None):
    try:
        docs_with_score = vector_store.similarity_search_with_score(query, k=top_k)
    except Exception as e:
        print("检索失败：", e)
        docs_with_score = []

    answers = []
    for doc, score in docs_with_score:
        level = (
            "High" if score >= SCORE_THRESHOLDS.get("high", 0.7)
            else ("Medium" if score >= SCORE_THRESHOLDS.get("medium", 0.5)
                  else "Low")
        )
        answers.append({
            "text": doc.page_content,
            "metadata": doc.metadata,
            "score": score,
            "reliability": level
        })

    context = "\n\n".join(a["text"] for a in answers)

    hist_str = ""
    if history:
        hist_entries = []
        for h in history[-3:]:
            hist_entries.append("用户: " + h["user"])
            hist_entries.append("助手: " + h["assistant"])
        hist_str = "\n".join(hist_entries)
        context = "历史对话：\n" + hist_str + "\n\n证据内容：\n" + context

    structured = generate_structured_summary(query, context)
    if structured is None:
        prompt = (
            "你是助手。根据下面的资料回答问题并给出简结论与建议：\n"
            "问题：" + query + "\n"
            + (("历史对话：\n" + hist_str + "\n") if hist_str else "")
            + "资料：\n" + context
        )
        res = call_llm(prompt)
        response = res if res else '【离线模式】请参考证据后再做判断。'
    else:
        response = json.dumps(structured, ensure_ascii=False, indent=2)

    return {
        "answers": answers,
        "response": response,
        "structured": structured
    }
