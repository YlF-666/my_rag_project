# 基于 RAG 执行链的简易问答系统

从零实现的 RAG（检索增强生成）问答系统，包含：

- ChromaDB 本地持久化向量库
- sentence-transformers 本地嵌入（也可配置 OpenAI 兼容 Embeddings）
- 相似度阈值过滤（抑制幻觉）
- 答案溯源（参考来源 + 相似度得分）
- 交互式循环问答

## 项目结构

```
data_analyisis1/
├── requirements.txt       # 依赖清单
├── config.py              # 全局配置（路径、阈值、模型接口）
├── data_loader.py         # 文档加载与切分
├── vector_store.py        # ChromaDB 向量库封装 + 自定义检索/阈值过滤
├── rag_chain.py           # RAG 执行链（拼装 Prompt、生成、溯源）
├── main.py                # 交互式循环问答入口
├── docs/                  # 示例文档（放入你的 .txt/.md 知识文档）
└── chroma_db/             # 向量库持久化目录（首次运行自动生成）
```

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 配置

所有配置集中在 `config.py`，也可用环境变量覆盖：

| 环境变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` | 大模型 API Key |
| `OPENAI_BASE_URL` | 大模型 base_url（切换 DeepSeek/Ollama 等） |
| `LLM_MODEL` | 大模型名称，如 `gpt-4` / `deepseek-chat` / `llama3` |
| `EMBEDDING_PROVIDER` | 嵌入服务：`local`（默认）或 `openai` |
| `EMBEDDING_MODEL` | 嵌入模型名称，默认 `all-MiniLM-L6-v2` |
| `OPENAI_EMBEDDING_MODEL` | OpenAI 兼容嵌入模型名，默认 `text-embedding-3-small` |

示例（PowerShell）：

```powershell
$env:OPENAI_API_KEY = "sk-xxxx"
$env:OPENAI_BASE_URL = "https://api.deepseek.com"
$env:LLM_MODEL = "deepseek-chat"
```

默认使用本地 `all-MiniLM-L6-v2`，从 Hugging Face 下载时自动使用 `https://hf-mirror.com`。大模型默认连接本机 Ollama 的 `qwen2.5:3b`（请求超时 120 秒并自动重试），也可通过以下环境变量覆盖为其他 OpenAI 兼容服务。若要提前下载嵌入模型到项目目录作为离线备选，可在项目根目录运行：

```powershell
py -3.11 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2', local_dir=r'models\all-MiniLM-L6-v2')"
```

如果 `models/all-MiniLM-L6-v2` 存在，程序只从该本地目录加载，不访问网络；否则使用镜像下载/加载默认模型。若要改用 OpenAI 兼容的 Embeddings API：

```powershell
$env:EMBEDDING_PROVIDER = "openai"
$env:OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
```

嵌入模型或服务发生变化后，必须运行 `python main.py --rebuild`，确保文档和问题使用相同的向量空间。

### 切换本地模型 Ollama

默认配置适用于已安装并启动的 [Ollama for Windows](https://ollama.com/download/windows)，以及已下载的 `qwen2.5:3b`。若尚未下载模型：

```powershell
$env:OLLAMA_HOST = "http://localhost:11434"
ollama pull qwen2.5:3b

$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen2.5:3b"
$env:OPENAI_API_KEY = "ollama"   # Ollama 不需要真实 key，但接口要求非空
python main.py
```

上述 `$env:` 设置只对当前 PowerShell 窗口有效；新开终端后需重新设置。Ollama 模型在本机运行，不需要云端 API Key。

## 3. 放入文档

将你的知识文档（`.txt` 或 `.md`）放入 `docs/` 目录即可，系统会自动加载并切分。

## 4. 运行

```bash
python main.py            # 首次构建向量库，之后自动复用
python main.py --rebuild  # 文档更新后强制重建向量库
```

运行后输入问题开始提问，输入 `exit` / `quit` / `退出` 结束：

```
你: 什么是 RAG？
助手: RAG 是……（基于检索到的资料生成）
参考来源: [RAG技术原理.txt#0, 得分0.72; 向量数据库与相似度检索.txt#1, 得分0.68]
```

## 5. 核心逻辑说明

- **持久化**：ChromaDB 使用 `PersistentClient`，向量与元数据落盘到 `chroma_db/`，重启不丢失。
- **相似度阈值过滤**：检索时计算 `相似度 = 1 - 余弦距离`，默认阈值 `SIMILARITY_THRESHOLD = 0.5`，低于阈值的文档被丢弃；若全部不达标，直接返回“无相关上下文，无法回答”，不调用大模型，从源头抑制幻觉。不同嵌入模型或知识库可在 `config.py` 中调整阈值。
- **答案溯源**：检索结果带入上下文时已标注来源文件名与相似度；生成后由 `format_sources` 追加“参考来源 + 得分”。

## 6. 常见问题

- **始终提示“无相关上下文”**：不同嵌入模型的相似度分布不同，可结合检索分数适当下调 `SIMILARITY_THRESHOLD`。
- **首次运行下载模型较慢 / 超时**：嵌入模型会自动下载到本地缓存。国内网络直连 huggingface.co 常超时，可先设置镜像再运行：
  ```powershell
  $env:HF_ENDPOINT = "https://hf-mirror.com"   # 或 $env:USE_HF_MIRROR = "1"
  ```
- **模型调用失败**：确认 API Key / base_url / model 配置正确，报错信息会直接显示在“助手”输出中。
