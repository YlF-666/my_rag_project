"""
main.py —— 交互式问答入口

功能：循环问答（while True），支持连续提问、模型回答与溯源展示；
输入 exit / quit / 退出 结束程序。

用法：
    python main.py            # 首次构建向量库，之后复用
    python main.py --rebuild  # 强制重建向量库（文档更新后使用）
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys

from openai import OpenAIError

from data_loader import load_documents
from vector_store import VectorStore
from rag_chain import RAGChain, format_sources


def main():
    rebuild = "--rebuild" in sys.argv

    print("=" * 60)
    print("        基于 RAG 执行链的简易问答系统")
    print("=" * 60)

    # 1. 加载并切分文档
    chunks = load_documents()
    print(f"[1/3] 文档切分完成，共 {len(chunks)} 个文本块")

    # 2. 构建 / 加载向量库
    vs = VectorStore()
    if rebuild or vs.collection.count() == 0:
        vs.build_index(chunks, reset=rebuild)
        print(f"[2/3] 向量库构建完成，已写入 {len(chunks)} 条向量")
    else:
        print(f"[2/3] 检测到已存在的向量库（{vs.collection.count()} 条），跳过重建")
        print("     （文档更新后请运行: python main.py --rebuild）")

    # 3. 初始化 RAG 链
    chain = RAGChain(vs)
    print("[3/3] RAG 链路就绪")
    print("-" * 60)
    print("输入问题开始提问；输入 exit / quit / 退出 结束。")
    print()

    # 4. 循环问答
    while True:
        try:
            question = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "退出"):
            print("再见！")
            break

        try:
            result = chain.answer(question)
        except OpenAIError as exc:
            print(f"\n[模型接口调用失败] {exc}", file=sys.stderr)
            continue

        print("\n助手:", result["answer"])
        print(format_sources(result["sources"]))
        print("-" * 60)


if __name__ == "__main__":
    main()
