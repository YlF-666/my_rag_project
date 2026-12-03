"""
config.py —— 全局配置中心

集中管理 RAG 系统的所有可调参数：路径、嵌入模型、文档切分、
检索参数、大模型接口。修改配置只需改这里，或设置环境变量。
"""
import os

# 优先使用 Hugging Face 国内镜像，需在加载模型相关库前设置。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ---------- 路径配置 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")           # 待加载的文档目录
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")    # 向量库持久化目录

# ---------- 嵌入模型配置 ----------
# 可选 local（sentence-transformers）或 openai。更换嵌入模型后请重建向量库。
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
LOCAL_EMBEDDING_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "all-MiniLM-L6-v2"
)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ---------- 文档切分配置 ----------
CHUNK_SIZE = 500          # 每个文本块的字符数
CHUNK_OVERLAP = 50        # 相邻文本块重叠字符数，避免语义被切断

# ---------- 检索配置 ----------
TOP_K = 5                 # 检索返回的最大文档块数
# 相似度阈值：低于该值的文档视为不相关，用于抑制幻觉。
# 不同嵌入模型的分数分布不同；如果过滤过严，可结合实际检索结果调整。
SIMILARITY_THRESHOLD = 0.5

# ---------- 大模型配置（OpenAI 兼容接口，可切换任意服务商/本地模型） ----------
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
# 兼容任意 base_url，例如：
#   DeepSeek: https://api.deepseek.com
#   Ollama:   http://localhost:11434/v1
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
# 可改为 gpt-4 / deepseek-chat / llama3 / qwen 等
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_TEMPERATURE = 0.0     # 生成温度，0 更稳定、更不易胡编
LLM_TIMEOUT = 120         # 本地模型首次加载或繁忙时允许更长的生成时间
LLM_MAX_RETRIES = 2
