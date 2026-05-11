"""
BasicRAG - 基础检索增强生成系统

本模块实现了一个基于本地大模型的RAG（Retrieval-Augmented Generation）系统，
主要功能包括：
1. 加载知识库文档（支持 .txt 和 .md 文件）
2. 文档分块与向量化（使用 Markdown 结构切分）
3. 文件级和chunk级的双层检索
4. 基于检索结果生成回答

依赖：
- langchain_community: 文档加载、向量数据库
- langchain_ollama: Ollama模型接口
- numpy: 向量运算
- python-dotenv: 环境变量管理
- semantic_splitter: Markdown 结构切分模块
"""

import os
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .semantic_splitter import SemanticSplitter, cosine_similarity


# 系统提示词模板
SYSTEM_PROMPT = """你是一个基于知识库回答问题的助手。
请严格依据提供的上下文回答问题。
如果上下文不足以回答，请明确说明"我无法从提供的知识库中找到足够信息"。
优先使用检索到的中文上下文作答。
如果上下文中包含代码，请在必要时引用关键代码片段并解释其作用。
回答时尽量简洁、准确。"""


class BasicRAG:
    """
    基础RAG系统核心类
    
    该类实现了完整的检索增强生成流程：
    1. 初始化时加载知识库并构建索引
    2. 提问时先进行文件级筛选，再进行chunk级检索
    3. 将检索结果作为上下文输入给LLM生成回答
    
    属性:
        knowledge_dir: 知识库目录路径
        chunk_size: 文档分块大小（字符数）
        chunk_overlap: 分块重叠大小（字符数）
        k: 返回的top-k chunk数量
        file_top_k: 文件级筛选返回的top-k文件数
        file_threshold: 文件级相似度阈值
        chunk_threshold: chunk级相似度阈值
        llm: 大语言模型客户端
        embeddings: 嵌入模型客户端
        chunks: 所有文档chunk列表
        file_chunks_map: 文件路径到chunk列表的映射
        file_embeddings: 文件路径到文件嵌入向量的映射
    """
    
    def __init__(
        self,
        knowledge_dir: str = "knowledge",
        chunk_size: int = 800,
        chunk_overlap: int = 0,
        k: int = 8,
        file_top_k: int = 5,
        file_threshold: float = 0.5,
        chunk_threshold: float = 0.4,
        semantic_split_threshold: float = 0.45,
    ) -> None:
        """
        初始化BasicRAG系统
        
        参数:
            knowledge_dir: 知识库目录名，默认"knowledge"
            chunk_size: 每个chunk的最大字符数，默认800
            chunk_overlap: 相邻chunk之间的重叠字符数，默认0
            k: 最终返回的chunk数量，默认8
            file_top_k: 文件级检索返回的文件数，默认5
            file_threshold: 文件级相似度阈值，低于此值的文件被过滤，默认0.5
            chunk_threshold: chunk级相似度阈值，低于此值的chunk被过滤，默认0.4
            semantic_split_threshold: 保留兼容旧配置，当前结构切分模式不使用
        """
        # 加载环境变量
        load_dotenv()

        # 配置参数
        self.knowledge_dir = (Path(__file__).resolve().parent.parent / knowledge_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.file_top_k = file_top_k
        self.file_threshold = file_threshold
        self.chunk_threshold = chunk_threshold
        self.semantic_split_threshold = semantic_split_threshold

        # 从环境变量读取Ollama配置
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.chat_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
        self.embedding_model = os.getenv(
            "OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b"
        )

        # 验证环境和模型
        self._validate_env()
        self._validate_ollama()
        
        # 初始化模型客户端
        self.llm = ChatOllama(model=self.chat_model, base_url=self.base_url)
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.base_url,
        )
        
        # 构建知识库索引
        self._build_index()

    def _validate_env(self) -> None:
        """
        验证环境配置
        
        检查知识库目录是否存在，若不存在则抛出异常
        """
        if not self.knowledge_dir.exists():
            raise ValueError(f"知识库目录不存在: {self.knowledge_dir}")

    def _validate_ollama(self) -> None:
        """
        验证Ollama服务和模型
        
        检查Ollama服务是否可访问，以及所需模型是否已下载
        """
        tags_url = f"{self.base_url}/api/tags"
        try:
            # 尝试连接Ollama服务
            with urlopen(tags_url) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise ValueError(
                f"无法连接到Ollama服务。请先启动Ollama，然后确保OLLAMA_BASE_URL正确: {self.base_url}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ollama响应格式错误: {tags_url}") from exc

        # 获取已下载的模型列表
        model_names = {model.get("name", "") for model in payload.get("models", [])}
        
        # 检查所需模型是否存在
        missing_models = [
            model_name
            for model_name in (self.chat_model, self.embedding_model)
            if model_name not in model_names
        ]
        
        if missing_models:
            commands = ", ".join(f"ollama pull {model_name}" for model_name in missing_models)
            raise ValueError(
                f"缺少必要的Ollama模型: {', '.join(missing_models)}。请先执行以下命令下载: {commands}"
            )

    def _load_documents(self) -> list:
        """
        加载知识库文档
        
        遍历knowledge_dir目录，加载所有.txt和.md文件
        
        返回:
            文档对象列表
        """
        documents = []
        # 支持.txt和.md两种格式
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
            raise ValueError(f"知识库目录 {self.knowledge_dir} 中未找到 .txt 或 .md 文件")
        return documents

    def _build_index(self) -> None:
        """
        构建知识库索引
        
        流程:
        1. 加载文档
        2. 使用 Markdown 结构切分进行文档分块
        3. 建立文件到chunk的映射
        4. 计算每个文件的平均嵌入向量（用于文件级检索）
        """
        # 加载文档
        documents = self._load_documents()
        
        # 使用结构切分器进行文档分块
        semantic_splitter = SemanticSplitter(
            embeddings=self.embeddings,
            threshold=self.semantic_split_threshold,
            max_chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        
        # 对每个文档进行结构切分
        chunks = []
        for doc in documents:
            text = doc.page_content
            source = doc.metadata.get("source", "")
            
            # 使用结构切分
            text_chunks = semantic_splitter.split(text)
            
            # 转换为Document对象
            for chunk_text in text_chunks:
                chunks.append(Document(
                    page_content=chunk_text,
                    metadata={"source": source}
                ))
        
        if not chunks:
            raise ValueError("文档已加载，但未生成任何chunk")

        # 保存所有chunk
        self.chunks = chunks

        # 建立文件到chunk的映射
        self.file_chunks_map: dict[str, list[Document]] = {}
        for chunk in chunks:
            file_path = chunk.metadata.get("source", "")
            if file_path not in self.file_chunks_map:
                self.file_chunks_map[file_path] = []
            self.file_chunks_map[file_path].append(chunk)

        # 计算每个文件的平均嵌入向量
        self.file_embeddings: dict[str, np.ndarray] = {}
        for file_path, file_chunks in self.file_chunks_map.items():
            chunk_embeddings = []
            for chunk in file_chunks:
                emb = self.embeddings.embed_query(chunk.page_content)
                chunk_embeddings.append(emb)
            # 计算文件级嵌入（所有chunk嵌入的平均值）
            self.file_embeddings[file_path] = np.mean(chunk_embeddings, axis=0)

    def _filter_files_by_threshold(self, question: str) -> list[tuple[str, float]]:
        """
        文件级检索：根据问题筛选相关文件
        
        将问题向量化后，与每个文件的嵌入向量计算余弦相似度，
        返回top-k个最相关的文件。
        
        参数:
            question: 用户问题
            
        返回:
            (文件路径, 相似度分数) 元组列表，按相似度降序排列
        """
        # 计算问题的嵌入向量
        question_embedding = self.embeddings.embed_query(question)
        scores = []
        
        # 遍历所有文件计算相似度
        for file_path, file_emb in self.file_embeddings.items():
            score = cosine_similarity(question_embedding, file_emb)
            scores.append((file_path, score))

        # 按相似度降序排序，取top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:self.file_top_k]

    def _search_chunks_in_files(
        self,
        file_scores: list[tuple[str, float]],
        question: str,
    ) -> list[tuple[Document, float]]:
        """
        Chunk级检索：在筛选出的文件中搜索最相关的chunk
        
        使用余弦相似度进行检索，过滤低于阈值的结果。
        
        参数:
            file_scores: 文件级检索结果，包含文件路径和相似度
            question: 用户问题
            
        返回:
            (Document对象, 余弦相似度) 元组列表，按相似度降序排列（相似度越大越相似）
        """
        # 计算问题的嵌入向量
        question_embedding = self.embeddings.embed_query(question)
        all_chunks: list[Document] = []

        # 收集所有候选文件中的chunk
        for file_path, _ in file_scores:
            file_chunks = self.file_chunks_map.get(file_path, [])
            all_chunks.extend(file_chunks)

        if not all_chunks:
            return []

        # 批量计算所有chunk的嵌入向量
        chunk_contents = [chunk.page_content for chunk in all_chunks]
        chunk_embeddings = self.embeddings.embed_documents(chunk_contents)
        
        # 使用NumPy向量化计算余弦相似度
        question_embedding_np = np.array(question_embedding)
        chunk_embeddings_np = np.array(chunk_embeddings)
        
        # 向量化计算所有相似度：cos_sim = (A·B) / (||A|| * ||B||)
        dot_products = np.dot(chunk_embeddings_np, question_embedding_np)
        chunk_norms = np.linalg.norm(chunk_embeddings_np, axis=1)
        question_norm = np.linalg.norm(question_embedding_np)
        similarities = dot_products / (chunk_norms * question_norm)
        
        # 组合结果
        docs_and_scores = list(zip(all_chunks, similarities))

        # 过滤低于阈值的结果（余弦相似度 >= chunk_threshold）
        results = [(doc, float(score)) for doc, score in docs_and_scores if score >= self.chunk_threshold]
        # 按相似度降序排序（相似度越大越相似）
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def ask(self, question: str) -> dict:
        """
        核心方法：处理用户提问
        
        完整的RAG流程：
        1. 文件级检索：筛选相关文件
        2. Chunk级检索：在相关文件中搜索具体内容
        3. 构建prompt：将检索结果作为上下文
        4. 调用LLM生成回答
        
        参数:
            question: 用户的问题
            
        返回:
            包含回答和来源信息的字典
            {
                "answer": 生成的回答内容,
                "sources": [
                    {
                        "source": 文件路径,
                        "content": chunk内容,
                        "score": 相似度分数
                    },
                    ...
                ]
            }
        """
        # 清理问题
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")

        # 双层检索
        candidate_files = self._filter_files_by_threshold(question)
        candidate_chunks = self._search_chunks_in_files(candidate_files, question)

        # 取top-k chunk
        top_chunks = candidate_chunks[:self.k]
        docs = [chunk for chunk, _ in top_chunks]
        
        # 构建上下文
        context = "\n\n".join(doc.page_content for doc in docs)

        # 构建完整prompt
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"上下文：\n{context or '无'}\n\n"
            f"问题：\n{question}"
        )
        
        # 调用LLM生成回答
        response = self.llm.invoke(prompt)

        # 整理来源信息
        sources = [
            {
                "source": doc.metadata.get("source", ""),
                "content": doc.page_content,
                "score": float(score),
            }
            for doc, score in top_chunks
        ]
        
        return {"answer": response.content, "sources": sources}
