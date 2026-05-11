import os
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import CharacterTextSplitter


SYSTEM_PROMPT = """你是一个基于知识库回答问题的助手。
请严格依据提供的上下文回答问题。
如果上下文不足以回答，请明确说明"我无法从提供的知识库中找到足够信息"。
优先使用检索到的中文上下文作答。
如果上下文中包含代码，请在必要时引用关键代码片段并解释其作用。
回答时尽量简洁、准确。"""


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class BasicRAG:
    def __init__(
        self,
        knowledge_dir: str = "knowledge",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        k: int = 8,
        file_top_k: int = 5,
        file_threshold: float = 0.5,
        chunk_threshold: float = 0.6,
    ) -> None:
        load_dotenv()

        self.knowledge_dir = (Path(__file__).resolve().parent.parent / knowledge_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.file_top_k = file_top_k
        self.file_threshold = file_threshold
        self.chunk_threshold = chunk_threshold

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
        self._build_index()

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

    def _build_index(self) -> None:
        documents = self._load_documents()
        splitter = CharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError("Knowledge files were loaded, but no chunks were generated.")

        self.chunks = chunks

        self.file_chunks_map: dict[str, list[Document]] = {}
        for chunk in chunks:
            file_path = chunk.metadata.get("source", "")
            if file_path not in self.file_chunks_map:
                self.file_chunks_map[file_path] = []
            self.file_chunks_map[file_path].append(chunk)

        self.file_embeddings: dict[str, np.ndarray] = {}
        for file_path, file_chunks in self.file_chunks_map.items():
            chunk_embeddings = []
            for chunk in file_chunks:
                emb = self.embeddings.embed_query(chunk.page_content)
                chunk_embeddings.append(emb)
            self.file_embeddings[file_path] = np.mean(chunk_embeddings, axis=0)

    def _filter_files_by_threshold(self, question: str) -> list[tuple[str, float]]:
        question_embedding = self.embeddings.embed_query(question)
        scores = []
        for file_path, file_emb in self.file_embeddings.items():
            score = cosine_similarity(question_embedding, file_emb)
            scores.append((file_path, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:self.file_top_k]

    def _search_chunks_in_files(
        self,
        file_scores: list[tuple[str, float]],
        question: str,
    ) -> list[tuple[Document, float]]:
        question_embedding = self.embeddings.embed_query(question)
        all_chunks: list[Document] = []

        for file_path, _ in file_scores:
            file_chunks = self.file_chunks_map.get(file_path, [])
            all_chunks.extend(file_chunks)

        if not all_chunks:
            return []

        temp_vectorstore = FAISS.from_documents(all_chunks, self.embeddings)
        docs_and_scores = temp_vectorstore.similarity_search_with_score(question, k=len(all_chunks))

        results = [(doc, score) for doc, score in docs_and_scores if score >= (1 - self.chunk_threshold)]
        results.sort(key=lambda x: x[1])
        return results

    def ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        candidate_files = self._filter_files_by_threshold(question)
        candidate_chunks = self._search_chunks_in_files(candidate_files, question)

        top_chunks = candidate_chunks[:self.k]
        docs = [chunk for chunk, _ in top_chunks]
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
                "score": float(score),
            }
            for doc, score in top_chunks
        ]
        return {"answer": response.content, "sources": sources}
