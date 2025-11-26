# embedding_model.py
import torch
from langchain_huggingface import HuggingFaceEmbeddings

# 统一嵌入模型实例，测试时 CPU，生产时可改成 cuda
device = "cuda" if torch.cuda.is_available() else "cpu"

embeddings = HuggingFaceEmbeddings(
    model_name="D:\\RAG\\Auto_Construction_Agent1\\bge-large-zh-v1___5",
    model_kwargs={'device': device},
    encode_kwargs={'normalize_embeddings': True}
)
