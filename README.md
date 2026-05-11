# Basic Local RAG

一个最小可运行的本地 RAG 示例。项目使用 FastAPI 提供 API 和静态聊天页，通过 Ollama 调用本地对话模型与嵌入模型，对本地 `knowledge/` 目录中的 `.txt` / `.md` 文档做结构切分、向量检索和问答生成。

当前 README 只描述仓库已跟踪的内容；知识库文件、Ollama 可执行文件、模型目录、虚拟环境和本地 `.env` 都需要在本机自行准备。

## 功能概览

- FastAPI 服务：提供首页、健康检查和问答接口。
- 本地模型：通过 Ollama 连接本地聊天模型和 embedding 模型。
- 知识库加载：递归读取 `knowledge/` 下的 `.txt` 与 `.md` 文件。
- 结构切分：按 Markdown 标题、段落、代码块、分隔线等结构切分并按长度打包。
- 两阶段检索：先用文件平均向量选出候选文件，再在候选文件的 chunk 中按余弦相似度检索。
- 前端页面：`static/index.html` 提供本地聊天界面，并展示回答来源片段和相关度分数。
- 切分调试：`debug_splitter.py` 可交互选择知识库文件并输出 chunk 结果。

## 仓库内容

```text
.
├── .gitignore
├── README.md
├── config/
│   └── .env.example
├── debug_splitter.py
├── requirements.txt
├── scripts/
│   └── start-ollama.ps1
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── rag.py
│   └── semantic_splitter.py
└── static/
    └── index.html
```

未被仓库跟踪但运行时需要的典型目录：

- `knowledge/`：本地知识库目录，放入 `.txt` / `.md` 文档。
- `ollama/`：便携式 Ollama 可执行文件目录。
- `ollama-models/`：Ollama 模型文件目录。
- `.venv/`：Python 虚拟环境。
- `.env`：本地环境变量文件。

## 核心流程

1. API 启动时，`src.app` 在 FastAPI lifespan 中创建 `BasicRAG` 实例。
2. `BasicRAG` 读取 `.env`，检查 `knowledge/` 是否存在，并访问 `OLLAMA_BASE_URL/api/tags` 确认所需模型已下载。
3. 系统加载 `knowledge/` 中的 `.txt` / `.md` 文档。
4. `SemanticSplitter` 按 Markdown/文本结构生成 chunk，默认最大长度为 800 字符。
5. 初始化阶段会为每个 chunk 生成 embedding，并将同一文件的 chunk embedding 取平均，作为文件级向量。
6. 提问时先计算问题向量，按文件级相似度取前 `file_top_k` 个候选文件。
7. 在候选文件的 chunk 中重新计算相似度，保留分数大于等于 `chunk_threshold` 的结果，并取前 `k` 个 chunk。
8. 将检索到的上下文和问题拼入提示词，调用 `ChatOllama` 生成答案。
9. API 返回 `answer` 和 `sources`，每个来源包含文件路径、chunk 内容和相似度分数。

说明：`file_threshold` 和 `semantic_split_threshold` 参数当前主要保留为兼容配置；实际文件级检索按 top-k 截取，结构切分不使用 embedding 阈值。

## 环境要求

- Windows PowerShell
- Python 3.10 或更高版本
- Ollama Windows zip 版本，解压到项目根目录的 `ollama/`
- 已下载的本地模型：
  - 聊天模型：`qwen3:4b`
  - 嵌入模型：`qwen3-embedding:0.6b`

## 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果 PowerShell 阻止执行脚本，可在当前终端临时放开执行策略：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## 准备 Ollama

下载 Ollama Windows zip 后，将 `ollama.exe` 放到：

```text
ollama/ollama.exe
```

首次启动并拉取默认模型：

```powershell
.\scripts\start-ollama.ps1 -PullModels
```

后续只启动服务：

```powershell
.\scripts\start-ollama.ps1
```

该脚本会把 `OLLAMA_MODELS` 指向项目内的 `ollama-models/`，然后执行便携式 `ollama.exe serve`。默认服务地址是 `http://127.0.0.1:11434`。

## 配置环境变量

复制示例配置：

```powershell
Copy-Item .\config\.env.example .\.env
```

默认内容如下：

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=qwen3:4b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

如需使用其他模型，先通过 Ollama 下载模型，再修改 `.env` 中的模型名。

## 准备知识库

创建 `knowledge/` 目录，并放入 UTF-8 编码的 `.txt` 或 `.md` 文件：

```powershell
New-Item -ItemType Directory -Force knowledge
```

示例：

```text
knowledge/
├── Python核心知识点.md
└── 数据库核心知识点.txt
```

注意：`knowledge/` 已在 `.gitignore` 中忽略，知识库内容默认不提交到仓库。

## 启动 API

确保 Ollama 服务已启动后，运行：

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn src.app:app --reload
```

访问地址：

- Web Chat: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## API 用法

请求：

```http
POST /ask
Content-Type: application/json

{
  "question": "RAG 的核心流程是什么？"
}
```

PowerShell 示例：

```powershell
$body = @{
  question = "RAG 的核心流程是什么？"
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

返回结构：

```json
{
  "answer": "模型生成的回答",
  "sources": [
    {
      "source": "knowledge/example.md",
      "content": "被检索到的 chunk 内容",
      "score": 0.72
    }
  ]
}
```

## 切分调试

`debug_splitter.py` 用于观察结构切分效果。它会读取 `knowledge/` 中的文件，要求在终端中选择一个文件，然后将切分结果写入 `debug_output/`。

```powershell
.\.venv\Scripts\Activate.ps1
python .\debug_splitter.py
```

调试脚本使用的默认切分参数：

- `max_chunk_size=800`
- `chunk_overlap=0`
- `debug=True`

## 主要文件说明

- `src/app.py`：FastAPI 应用入口，定义 `/`、`/health`、`/ask`。
- `src/rag.py`：RAG 主流程，包括环境检查、Ollama 模型检查、知识库加载、索引构建、检索和问答。
- `src/semantic_splitter.py`：结构感知文本切分器和余弦相似度工具函数。
- `static/index.html`：无构建步骤的本地聊天页面，直接调用 `/health` 和 `/ask`。
- `scripts/start-ollama.ps1`：便携式 Ollama 启动脚本，可选拉取默认模型。
- `config/.env.example`：Ollama 服务地址和模型名示例。
- `debug_splitter.py`：切分结果调试脚本。
- `requirements.txt`：Python 依赖列表。

## 常见问题

### 启动 API 时提示知识库目录不存在

创建 `knowledge/` 目录，并至少放入一个 `.txt` 或 `.md` 文件。

### 提示无法连接 Ollama

先运行：

```powershell
.\scripts\start-ollama.ps1
```

并确认 `.env` 中的 `OLLAMA_BASE_URL` 是 `http://127.0.0.1:11434` 或你的实际 Ollama 地址。

### 提示缺少模型

执行：

```powershell
.\scripts\start-ollama.ps1 -PullModels
```

或手动下载 `.env` 中配置的模型。

### 回答没有来源

当前 chunk 检索会过滤低于 `chunk_threshold` 的结果。如果问题和知识库内容相似度过低，`sources` 可能为空，模型会在无上下文或少上下文情况下回答。可以换一个更贴近知识库的问题，或在代码中调整 `BasicRAG` 的阈值参数。
