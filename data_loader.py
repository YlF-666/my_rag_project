"""
data_loader.py —— 文档加载与切分

功能：
1. 扫描 docs/ 目录下的所有 .txt/.md 文档
2. 使用 RecursiveCharacterTextSplitter 将长文档切分为文本块（chunk）
3. 为每个 chunk 附加元数据（source 文件名、chunk_id 序号），供后续溯源使用
"""
import os
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def load_documents(docs_dir: str = None) -> List[Dict]:
    """
    加载文档并切分。

    返回：[{"text": 文本块内容, "metadata": {"source": 文件名, "chunk_id": 序号}}, ...]
    """
    docs_dir = docs_dir or config.DOCS_DIR
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(
            f"文档目录不存在: {docs_dir}，请先创建该目录并放入 .txt/.md 文档"
        )

    # 1. 读取目录下所有 txt/md 文件
    raw_docs = []
    for fname in sorted(os.listdir(docs_dir)):
        fpath = os.path.join(docs_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if not fname.lower().endswith((".txt", ".md")):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            raw_docs.append({"source": fname, "content": f.read()})

    if not raw_docs:
        raise FileNotFoundError(f"目录 {docs_dir} 下没有找到任何 .txt/.md 文档")

    # 2. 递归切分器：按段落/句子/标点层级切分，并保留重叠区
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )

    # 3. 切分并附加元数据
    chunks = []
    for doc in raw_docs:
        texts = splitter.split_text(doc["content"])
        for idx, text in enumerate(texts):
            text = text.strip()
            if not text:
                continue
            chunks.append({
                "text": text,
                "metadata": {"source": doc["source"], "chunk_id": idx},
            })

    return chunks
