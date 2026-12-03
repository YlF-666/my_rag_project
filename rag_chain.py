"""
rag_chain.py —— RAG 执行链

端到端链路：
用户提问 -> 向量检索 -> 相似度过滤 -> 检索结果格式化 -> 上下文拼装
-> 大模型生成 -> 输出解析 -> 后处理（拼接参考来源及得分）
"""
from typing import List, Dict

from openai import OpenAI

import config
from vector_store import VectorStore


SYSTEM_PROMPT = (
    "你是一个严谨、基于事实的问答助手。"
    "请只依据下面提供的【参考资料】回答用户问题，禁止编造资料中没有的内容。"
    "如果资料不足以回答问题，请直接说明“资料不足，无法回答”。"
)

NO_CONTEXT_ANSWER = (
    "我是基于特定文档的 RAG 助手，知识库未收录此闲聊内容，请提问文档相关问题。"
)
GREETING_QUESTIONS = {"你好", "您好", "嗨", "哈喽", "你是谁", "你叫什么"}


def format_context(hits: List[Dict]) -> str:
    """检索结果格式化：把每个命中的文本块连同来源、得分拼成一段上下文。"""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(
            f"[资料{i}] 来源:{h['source']}#{h['chunk_id']} | "
            f"相似度:{h['score']}\n{h['text']}"
        )
    return "\n\n".join(blocks)


def build_messages(context: str, question: str) -> List[Dict]:
    """上下文拼装：系统指令 + 检索上下文 + 用户问题。"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【参考资料】\n{context}\n\n【用户问题】\n{question}"},
    ]


def format_sources(hits: List[Dict]) -> str:
    """后处理：把参考来源与相似度得分拼接成可读字符串，用于答案溯源。"""
    if not hits:
        return "参考来源: 无"
    parts = [
        f"{h['source']}#{h['chunk_id']}, 得分{h['score']}"
        for h in hits
    ]
    return "参考来源: [" + "; ".join(parts) + "]"


class RAGChain:
    """RAG 执行链：检索 -> 过滤 -> 拼装 -> 生成 -> 溯源。"""

    def __init__(self, vector_store: VectorStore, llm_client: OpenAI = None):
        self.vector_store = vector_store
        self.llm_client = llm_client or self._init_llm()

    @staticmethod
    def _init_llm() -> OpenAI:
        # 兼容任意 OpenAI 协议的大模型服务：通过 base_url 切换 DeepSeek/Ollama 等
        return OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            timeout=config.LLM_TIMEOUT,
            max_retries=config.LLM_MAX_RETRIES,
        )

    def answer(self, question: str) -> Dict:
        """执行完整 RAG 流程，返回 {"answer": 答案, "sources": 参考来源列表}。"""
        normalized_question = question.strip().rstrip(" \t\r\n，。！？!?、；;：:")
        if normalized_question in GREETING_QUESTIONS:
            return {"answer": NO_CONTEXT_ANSWER, "sources": []}

        # 1. 向量检索 + 相似度阈值过滤
        hits = self.vector_store.retrieve(question)

        # 2. 抑制幻觉：检索结果全部不达标，直接返回，不调用大模型
        if not hits:
            return {"answer": NO_CONTEXT_ANSWER, "sources": []}

        # 3. 检索结果格式化 + 上下文拼装
        context = format_context(hits)
        messages = build_messages(context, question)

        # 4. 大模型生成 + 输出解析
        response = self.llm_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=config.LLM_TEMPERATURE,
        )
        answer = response.choices[0].message.content
        if answer is None:
            raise RuntimeError("大模型返回了空答案")
        answer = answer.strip()

        # 5. 后处理：返回答案 + 参考来源（供上层展示溯源）
        return {"answer": answer, "sources": hits}
