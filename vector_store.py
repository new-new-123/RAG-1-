# vector_store.py
import os
import shutil
from embedding_model import embeddings
from config import VECTOR_DB_PATH
try:
    from langchain_chroma import Chroma
    HAS_CHROMA = True
except ImportError:
    try:
        from langchain_community.vectorstores import Chroma as ChromaCommunity
        Chroma = ChromaCommunity
        HAS_CHROMA = True
    except ImportError as e:
        HAS_CHROMA = False
        print(f"❌ 未找到 Chroma 向量库依赖：{str(e)}")

def build_vector_store(docs, force_rebuild=False):
    """
    构建或加载 Chroma 向量库
    :param docs: langchain Document 列表
    :param force_rebuild: 是否强制重建
    :return: Chroma 向量库对象 或 None
    """
    if not HAS_CHROMA:
        print("❌ 无法构建向量库：未安装 Chroma 相关依赖")
        return None

    if force_rebuild and os.path.exists(VECTOR_DB_PATH):
        try:
            shutil.rmtree(VECTOR_DB_PATH)
            print(f"ℹ️ 已删除旧向量库：{VECTOR_DB_PATH}")
        except Exception as e:
            print(f"⚠️ 强制删除旧向量库失败：{str(e)}")

    os.makedirs(VECTOR_DB_PATH, exist_ok=True)
    print(f"ℹ️ 向量库存储路径：{VECTOR_DB_PATH}")

    try:
        if not isinstance(docs, list) or len(docs) == 0:
            raise ValueError(f"输入文档无效：{type(docs)}, 长度：{len(docs)}")

        # 判断是否已有库且不强制重建
        if os.path.exists(VECTOR_DB_PATH) and not force_rebuild:
            print("ℹ️ 检测到已有向量库存储目录，尝试加载")
            vs = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
        else:
            print("ℹ️ 开始从文档构建新的向量库 …")
            vs = Chroma.from_documents(
                documents=docs,
                embedding=embeddings,
                persist_directory=VECTOR_DB_PATH
            )
            try:
                vs.persist()
                print("ℹ️ 手动调用 persist() 完成")
            except Exception:
                print("ℹ️ persist() 方法自动完成或不可用")

        # 尝试获取文档数
        try:
            doc_count = vs._collection.count()
        except Exception as e_count:
            print(f"⚠️ 无法获取文档数：{str(e_count)}")
            doc_count = None

        print(f"✅ 向量库构建/加载完成！文档数：{doc_count}, 输入文档数：{len(docs)}")
        return vs

    except Exception as e:
        print(f"❌ 向量库构建/加载失败：{str(e)}")
        import traceback; traceback.print_exc()
        if os.path.exists(VECTOR_DB_PATH):
            try:
                shutil.rmtree(VECTOR_DB_PATH)
                print(f"ℹ️ 清理残余目录：{VECTOR_DB_PATH}")
            except Exception as e2:
                print(f"⚠️ 清理失败：{str(e2)}")
        return None
