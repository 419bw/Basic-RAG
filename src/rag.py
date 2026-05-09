import os
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import CharacterTextSplitter


SYSTEM_PROMPT = """你是一个基于知识库回答问题的助手。
请严格依据提供的上下文回答问题。
如果上下文不足以回答，请明确说明“我无法从提供的知识库中找到足够信息”。
优先使用检索到的中文上下文作答。
如果上下文中包含代码，请在必要时引用关键代码片段并解释其作用。
回答时尽量简洁、准确。"""


class BasicRAG:
    def __init__(
        self,
        knowledge_dir: str = "knowledge",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        k: int = 4,
    ) -> None:
        load_dotenv()

        self.knowledge_dir = (Path(__file__).resolve().parent.parent / knowledge_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.chat_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
        self.embedding_model = os.getenv(
            "OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b"
        )

        self._validate_env()
        self._validate_ollama()
        self.llm = ChatOllama(model=self.chat_model, base_url=self.base_url)
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.base_url,
        )
        self.retriever = self._build_retriever()

    def _validate_env(self) -> None:
        if not self.knowledge_dir.exists():
            raise ValueError(f"Knowledge directory not found: {self.knowledge_dir}")

    def _validate_ollama(self) -> None:
        tags_url = f"{self.base_url}/api/tags"
        try:
            with urlopen(tags_url) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise ValueError(
                "Failed to connect to Ollama. Start Ollama first, then ensure "
                f"OLLAMA_BASE_URL is correct: {self.base_url}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Unexpected Ollama response from {tags_url}") from exc

        model_names = {model.get("name", "") for model in payload.get("models", [])}
        missing_models = [
            model_name
            for model_name in (self.chat_model, self.embedding_model)
            if model_name not in model_names
        ]
        if missing_models:
            commands = ", ".join(f"ollama pull {model_name}" for model_name in missing_models)
            raise ValueError(
                "Missing Ollama model(s): "
                f"{', '.join(missing_models)}. Pull them first with: {commands}"
            )

    def _load_documents(self) -> list:
        documents = []
        for pattern in ("**/*.txt", "**/*.md"):
            loader = DirectoryLoader(
                str(self.knowledge_dir),
                glob=pattern,
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
                show_progress=False,
            )
            documents.extend(loader.load())

        if not documents:
            raise ValueError(f"No .txt or .md files found under {self.knowledge_dir}")
        return documents

    def _build_retriever(self):
        documents = self._load_documents()
        splitter = CharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError("Knowledge files were loaded, but no chunks were generated.")

        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        return vectorstore.as_retriever(search_kwargs={"k": self.k})

    def ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        docs = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"上下文：\n{context or '无'}\n\n"
            f"问题：\n{question}"
        )
        response = self.llm.invoke(prompt)

        sources = [
            {
                "source": doc.metadata.get("source", ""),
                "content": doc.page_content,
            }
            for doc in docs
        ]
        return {"answer": response.content, "sources": sources}
