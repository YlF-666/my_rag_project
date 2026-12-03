"""
vector_store.py —— ChromaDB 向量库封装

功能：
1. 初始化本地持久化向量库（PersistentClient，数据落盘到 chroma_db/）
2. 使用 sentence-transformers 或 OpenAI 兼容 API 生成嵌入向量
3. 将文档块 + 元数据写入向量库
4. 自定义检索函数：相似度阈值过滤（低于阈值直接丢弃，抑制幻觉）
"""
import os
import uuid
from typing import List, Dict, Optional

import chromadb
from openai import OpenAI

import config


class VectorStore:
    """封装 ChromaDB 的本地持久化向量库，并提供带相似度阈值过滤的检索。"""

    def __init__(self, persist_dir: str = None, collection_name: str = "rag_docs"):
        persist_dir = persist_dir or config.CHROMA_DIR
        self.collection_name = collection_name
        # 持久化客户端：数据写入本地磁盘，重启后依然存在
        self.client = chromadb.PersistentClient(path=persist_dir)
        # hnsw:space=cosine -> 使用余弦距离，相似度 score = 1 - distance
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = None
        self._embedding_client = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """使用配置的本地或 OpenAI 兼容嵌入模型生成向量。"""
        if not texts:
            return []

        if config.EMBEDDING_PROVIDER == "local":
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                local_model_path = config.LOCAL_EMBEDDING_MODEL_PATH
                model_name_or_path = (
                    local_model_path
                    if os.path.isdir(local_model_path)
                    else config.EMBEDDING_MODEL_NAME
                )
                print(f"[VectorStore] 加载嵌入模型 {model_name_or_path} ...")
                self._embedder = SentenceTransformer(
                    model_name_or_path,
                    local_files_only=os.path.isdir(local_model_path),
                )
            return self._embedder.encode(texts, normalize_embeddings=True).tolist()

        if config.EMBEDDING_PROVIDER == "openai":
            if self._embedding_client is None:
                self._embedding_client = OpenAI(
                    api_key=config.LLM_API_KEY,
                    base_url=config.LLM_BASE_URL,
                )
            response = self._embedding_client.embeddings.create(
                model=config.OPENAI_EMBEDDING_MODEL,
                input=texts,
            )
            return [
                item.embedding
                for item in sorted(response.data, key=lambda item: item.index)
            ]

        raise ValueError(
            "EMBEDDING_PROVIDER 必须是 'local' 或 'openai'，"
            f"当前值为 {config.EMBEDDING_PROVIDER!r}"
        )

    def build_index(self, chunks: List[Dict], reset: bool = False) -> int:
        """
        将文档块（text + metadata）批量写入向量库。
        reset=True 时先清空旧数据再重建。
        """
        if reset:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self.embed(texts)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [c["metadata"] for c in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        自定义检索函数：
        1. 将 query 编码为向量，检索 top_k 个最近邻；
        2. 相似度 = 1 - 余弦距离；
        3. 应用相似度阈值过滤：低于阈值的直接丢弃（抑制幻觉）。

        返回：[{"text", "source", "chunk_id", "score"}, ...]
        若所有结果均不达标，返回空列表。
        """
        top_k = config.TOP_K if top_k is None else top_k
        threshold = config.SIMILARITY_THRESHOLD if threshold is None else threshold
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold 必须在 -1 到 1 之间")
        if not query.strip() or self.collection.count() == 0:
            return []

        query_embedding = self.embed([query])
        result_count = min(top_k, self.collection.count())

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=result_count,
            include=["documents", "metadatas", "distances"],
        )

        docs = result["documents"][0]
        metas = result["metadatas"][0]
        distances = result["distances"][0]

        hits = []
        for doc, meta, dist in zip(docs, metas, distances):
            score = 1.0 - dist  # 余弦距离 -> 余弦相似度
            if score >= threshold:
                hits.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "chunk_id": meta.get("chunk_id", -1),
                    "score": round(score, 4),
                })
        return hits
