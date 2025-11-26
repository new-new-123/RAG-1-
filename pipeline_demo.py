# pipeline_demo.py
import traceback
from document_processor import load_all_documents
from vector_store import build_vector_store
from qa_system import retrieve_and_answer

def chat_loop(vector_store):
    print("\n\n" + "="*50)
    print("📌 进入智能问答模式（输入 'exit' 退出，'clear' 清空历史）")
    history = []
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    

    while True:
        try:
            user_query = input("\n请输入你的问题：").strip()
            if user_query.lower() == 'exit':
                print("👋 感谢使用，再见！")
                break
            if user_query.lower() == 'clear':
                history = []
                print("🧹 已清空对话历史")
                continue
            if not user_query:
                continue

            context_query = user_query
            if history:
                context_history = "\n".join(f"用户: {h['user']}\n助手: {h['assistant']}" for h in history[-3:])
                context_query = f"历史对话：\n{context_history}\n\n当前问题：{user_query}"

            # 调用 QA 系统
            result = retrieve_and_answer(
                query=context_query,
                vector_store=vector_store,
                top_k=3,
                history=history
            )

            print("\n-- 回答 --")
            print(result["response"])

            if result.get("answers"):
                print("\n-- 相关证据 --")
                for idx, ev in enumerate(result["answers"], start=1):
                    print(f"{idx}. 相似度: {ev['score']:.3f} | 可靠性: {ev['reliability']}")

            history.append({"user": user_query, "assistant": result["response"]})

        except Exception as e:
            print(f"❌ 操作失败：{str(e)}")
            traceback.print_exc()

if __name__ == '__main__':
    try:
        print('📘 加载文档并构建向量库...')
        docs = load_all_documents()
        if not docs:
            raise ValueError("加载的文档为空，请检查文件路径与格式")
        print(f"✅ 成功加载 {len(docs)} 条文档")

        vs = build_vector_store(docs, force_rebuild=False)
        if not vs:
            raise ValueError("向量库构建或加载失败，程序终止")

        print("ℹ️ 向量库准备完成，开始进入聊天模式")
        chat_loop(vs)

    except Exception as main_e:
        print(f"\n❌ 程序初始化失败：{str(main_e)}")
        traceback.print_exc()
