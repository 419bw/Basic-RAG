"""
BasicRAG API 服务

本模块实现了基于 FastAPI 的 RAG 系统 REST API，提供以下功能：
1. 首页路由：返回前端页面
2. 健康检查接口
3. 问答接口：接收用户问题，返回基于知识库的回答

依赖：
- fastapi: Web框架
- pydantic: 数据验证
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .rag import BasicRAG


# 项目基础目录
BASE_DIR = Path(__file__).resolve().parent.parent
# 前端页面路径
INDEX_FILE = BASE_DIR / "static" / "index.html"


class AskRequest(BaseModel):
    """
    问答请求数据模型
    
    属性:
        question: 用户的问题字符串
    """
    question: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理器
    
    在应用启动时初始化 RAG 系统，在应用关闭时清理资源。
    
    参数:
        app: FastAPI 应用实例
    """
    try:
        # 初始化 RAG 系统
        app.state.rag = BasicRAG()
    except Exception as exc:
        raise RuntimeError(f"RAG 应用初始化失败: {exc}") from exc
    yield


# 创建 FastAPI 应用实例
app = FastAPI(
    title="Basic Local RAG API",
    version="0.1.0",
    lifespan=lifespan
)


@app.get("/", response_class=FileResponse)
def home() -> FileResponse:
    """
    首页路由
    
    返回前端静态页面，供用户交互使用
    
    返回:
        FileResponse: 前端 HTML 页面
    """
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health() -> dict:
    """
    健康检查接口
    
    用于检查服务是否正常运行
    
    返回:
        dict: 包含状态信息的字典
    """
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    """
    问答接口
    
    接收用户问题，调用 RAG 系统生成回答
    
    参数:
        request: AskRequest 对象，包含用户问题
        
    返回:
        dict: 包含回答和来源信息的字典
        
    异常:
        HTTPException 400: 参数错误（如问题为空）
        HTTPException 500: RAG 请求处理失败
    """
    try:
        return app.state.rag.ask(request.question)
    except ValueError as exc:
        # 参数验证失败
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # 其他未知错误
        raise HTTPException(status_code=500, detail=f"RAG 请求失败: {exc}") from exc