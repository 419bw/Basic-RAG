# Basic Local RAG with Portable Ollama

这是一个最小可运行的 RAG 示例，使用：

- FastAPI
- LangChain
- FAISS
- Ollama
- Qwen 本地模型

核心流程：

1. 读取 `knowledge/` 下的文本文件
2. 使用 `CharacterTextSplitter` 切分文本
3. 用 `OllamaEmbeddings` 生成向量并写入 `FAISS`
4. **两阶段召回：**
   - 阶段1：文件级预筛选（按阈值选择候选文件）
   - 阶段2：Chunk级细召回（在候选文件中精确检索）
5. 将"问题 + 上下文"发送给 `ChatOllama` 生成回答

默认模型：

- 聊天模型：`qwen3:4b`
- 向量模型：`qwen3-embedding:0.6b`

这个组合更适合中文知识文档，并且能兼顾少量代码内容，在 8GB 显存机器上也比较容易跑起来。

本项目采用 **便携式 Ollama** 目录方案：

```text
基础RAG/
├── src/
│   ├── __init__.py
│   ├── app.py
│   └── rag.py
├── scripts/
│   └── start-ollama.ps1
├── config/
│   └── .env.example
├── knowledge/
├── tests/
├── _archive/                   # 已忽略，不提交
├── ollama/                    # Ollama可执行文件（需下载）
├── ollama-models/             # 模型文件（自动生成）
├── .gitignore
├── README.md
└── requirements.txt
```

这样可以把：

- Ollama 可执行文件放在项目内
- 模型文件放在项目内
- 整个 RAG 项目一起迁移到其他磁盘或目录

## 1. 创建虚拟环境

```powershell
python -m venv .venv
```

激活虚拟环境：

```powershell
.venv\Scripts\Activate.ps1
```

如果 PowerShell 阻止执行脚本，可以先执行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## 2. 安装依赖

```powershell
pip install -r requirements.txt
```

## 3. 下载便携式 Ollama

到 GitHub 官方 Releases 下载 Windows zip 版本：

官方地址：

- GitHub Releases: `https://github.com/ollama/ollama/releases`

下载后解压到项目根目录下的 `ollama/` 文件夹，确保最终路径类似：

```text
基础RAG/ollama/ollama.exe
```

## 4. 启动便携式 Ollama

项目已经提供启动脚本 `start-ollama.ps1`。

首次运行时，建议直接让脚本顺手拉模型：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\start-ollama.ps1 -PullModels
```

这会做四件事：

1. 把模型目录固定到当前项目下的 `ollama-models/`
2. 拉取 `qwen3:4b`
3. 拉取 `qwen3-embedding:0.6b`
4. 启动 Ollama 本地服务

后续启动就不需要重复拉模型了：

```powershell
.\start-ollama.ps1
```

默认服务地址仍然是 `http://127.0.0.1:11434`。

## 5. 配置环境变量

复制 `config\.env.example` 为 `.env`：

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=qwen3:4b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

## 6. 准备知识库

把你的 `.txt` 或 `.md` 文件放到 `knowledge/` 目录下。

示例文件已经提供：`knowledge/sample.txt`

## 7. 启动 API 服务

```powershell
.venv\Scripts\Activate.ps1
uvicorn src.app:app --reload
```

启动后访问：

- Web Chat: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/health`
- Swagger 文档: `http://127.0.0.1:8000/docs`

如果启动失败，请优先检查：

- `基础RAG/ollama/ollama.exe` 是否存在
- `scripts\start-ollama.ps1` 是否已经启动了 Ollama
- `qwen3:4b` 和 `qwen3-embedding:0.6b` 是否已经下载到 `ollama-models/`
- `.env` 中的 `OLLAMA_BASE_URL` 是否正确

## 8. 调用接口

### PowerShell

```powershell
$body = @{
  question = "RAG 的核心流程是什么？"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -ContentType "application/json" -Body $body
```

### curl

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"RAG 的核心流程是什么？\"}"
```

## 返回示例

```json
{
  "answer": "RAG 的核心流程包括知识库切分、向量化建库、检索相关片段，以及结合上下文生成答案。",
  "sources": [
    {
      "source": "knowledge/sample.txt",
      "content": "...",
      "score": 0.85
    }
  ]
}
```

## 便携式使用说明

- `ollama/` 放官方 zip 解压出的可执行文件
- `ollama-models/` 放模型文件，由启动脚本自动指定
- 迁移项目时，只要保留这两个目录和代码目录即可
- 如果不想把模型和二进制提交到仓库，`.gitignore` 已经忽略了 `ollama/` 和 `ollama-models/`
