"""
smoke_test.py —— 离线冒烟测试（不调用大模型）

验证核心链路：文档加载 -> 切分 -> 嵌入 -> 向量库写入 -> 阈值过滤检索。
无需大模型 API Key 即可运行，用于确认 RAG 的检索与抑制幻觉逻辑正常。
"""
import tempfile

import config
from data_loader import load_documents
from vector_store import VectorStore


def main():
    print("=" * 60)
    print("1) 文档加载与切分")
    print("=" * 60)
    chunks = load_documents()
    print(f"共切分得到 {len(chunks)} 个文本块")
    for c in chunks[:3]:
        print(f"  - [{c['metadata']['source']}#{c['metadata']['chunk_id']}] {c['text'][:36]}...")

    with tempfile.TemporaryDirectory(prefix="rag-smoke-test-") as temp_chroma_dir:
        print("\n" + "=" * 60)
        print("2) 构建临时向量库（测试结束后自动删除）")
        print("=" * 60)
        vs = VectorStore(persist_dir=temp_chroma_dir)
        try:
            n = vs.build_index(chunks, reset=True)
            print(f"已写入 {n} 条向量，集合当前共 {vs.collection.count()} 条")

            print("\n" + "=" * 60)
            print(f"3) 检索测试：相关查询（阈值 {config.SIMILARITY_THRESHOLD}）")
            print("=" * 60)
            hits = vs.retrieve(
                "什么是 RAG？",
                threshold=config.SIMILARITY_THRESHOLD,
            )
            print(f"命中 {len(hits)} 条：")
            for h in hits:
                print(f"  - {h['source']} 得分={h['score']} | {h['text'][:40]}...")
            if not hits:
                raise AssertionError("相关查询未检索到任何结果")

            print("\n" + "=" * 60)
            print(f"4) 检索测试：无关查询（阈值 {config.SIMILARITY_THRESHOLD}，应命中 0 条）")
            print("=" * 60)
            unrelated_hits = vs.retrieve(
                "今晚吃什么外卖？",
                threshold=config.SIMILARITY_THRESHOLD,
            )
            print(f"命中 {len(unrelated_hits)} 条：")
            for h in unrelated_hits:
                print(f"  - {h['source']} 得分={h['score']} | {h['text'][:40]}...")
            if unrelated_hits:
                raise AssertionError(
                    "无关查询出现误命中，请检查相似度阈值设置"
                )
            print("✓ 正确返回空，RAG 链将回复「无相关上下文，无法回答」")
        finally:
            vs.client.close()


if __name__ == "__main__":
    main()
