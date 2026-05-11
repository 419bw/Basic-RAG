#!/usr/bin/env python3
"""
语义切分调试脚本

用于测试和调试语义切分效果，使用实际知识库文件进行测试。
切分结果会保存到 debug_output/ 目录中。
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from src.semantic_splitter import SemanticSplitter

# 加载环境变量
load_dotenv()

def load_knowledge_files(knowledge_dir: str = "knowledge") -> list:
    """
    加载知识库目录中的所有文件
    
    参数:
        knowledge_dir: 知识库目录名
        
    返回:
        文件路径列表
    """
    knowledge_path = Path(__file__).resolve().parent / knowledge_dir
    files = []
    
    if not knowledge_path.exists():
        print(f"错误：知识库目录不存在: {knowledge_path}")
        return []
    
    # 支持 .txt 和 .md 文件
    for pattern in ("**/*.txt", "**/*.md"):
        files.extend(sorted(knowledge_path.glob(pattern)))
    
    return files

def select_file(files: list) -> tuple:
    """
    让用户选择一个文件
    
    参数:
        files: 文件路径列表
        
    返回:
        (文件内容, 文件名)
    """
    print("\n知识库文件列表:")
    print("-" * 60)
    for i, file_path in enumerate(files, 1):
        print(f"{i}. {file_path.name}")
    print("-" * 60)
    
    while True:
        try:
            choice = int(input("\n请选择要测试的文件序号 (1-{}): ".format(len(files))))
            if 1 <= choice <= len(files):
                selected_file = files[choice - 1]
                print(f"\n已选择: {selected_file.name}")
                
                # 读取文件内容
                with open(selected_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                print(f"文件大小: {len(content)} 字符")
                return content, selected_file.name
            else:
                print(f"请输入有效的序号 (1-{len(files)})")
        except ValueError:
            print("请输入数字")

def select_threshold() -> float:
    """
    让用户选择阈值进行测试（方法2专用：语义变化相似度阈值）
    
    返回:
        选中的阈值
    """
    # 方法2的阈值范围：0.80-0.97（语义变化相似度，越高要求越严格）
    thresholds = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.97]
    
    print("\n可选阈值列表（方法2：语义变化相似度）:")
    print("-" * 60)
    for i, threshold in enumerate(thresholds, 1):
        print(f"{i}. {threshold}")
    print("-" * 60)
    print("提示：阈值越高，切分越频繁，chunk越细")
    print("      推荐从 0.86 或 0.88 开始测试")
    
    while True:
        try:
            choice = int(input("\n请选择阈值序号 (1-{}): ".format(len(thresholds))))
            if 1 <= choice <= len(thresholds):
                return thresholds[choice - 1]
            else:
                print(f"请输入有效的序号 (1-{len(thresholds)})")
        except ValueError:
            print("请输入数字")

def save_split_result(
    file_name: str,
    threshold: float,
    chunks: list,
    output_dir: str = "debug_output"
) -> str:
    """
    将所有切分出来的chunk保存到一个文件中
    
    参数:
        file_name: 源文件名
        threshold: 使用的阈值
        chunks: 切分后的chunk列表
        output_dir: 输出目录
        
    返回:
        输出文件路径
    """
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 生成文件名
    base_name = Path(file_name).stem
    output_file = output_path / f"{base_name}_threshold_{threshold}_chunks.txt"
    
    # 计算统计信息
    total_length = sum(len(c) for c in chunks)
    avg_length = total_length // len(chunks) if chunks else 0
    max_length = max(len(c) for c in chunks) if chunks else 0
    min_length = min(len(c) for c in chunks) if chunks else 0
    
    # 构建输出内容
    content = []
    content.append("=" * 80)
    content.append(f"语义切分结果")
    content.append(f"源文件: {file_name}")
    content.append(f"阈值: {threshold}")
    content.append(f"切分后chunk数: {len(chunks)}")
    content.append(f"平均chunk长度: {avg_length} 字符")
    content.append(f"最长chunk: {max_length} 字符")
    content.append(f"最短chunk: {min_length} 字符")
    content.append("=" * 80)
    content.append("")
    
    # 添加每个chunk
    for i, chunk in enumerate(chunks):
        content.append(f"--- Chunk {i} (长度: {len(chunk)} 字符) ---")
        content.append(chunk)
        content.append("")  # 空行分隔
    
    # 写入文件
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
    
    print(f"\n✓ 切分结果已保存到: {output_file}")
    print(f"  共 {len(chunks)} 个chunk")
    return str(output_file)

def main():
    # 配置
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    
    # 加载知识库文件
    files = load_knowledge_files()
    if not files:
        print("没有找到知识库文件")
        return
    
    # 选择测试文件
    test_text, file_name = select_file(files)
    
    # 创建嵌入模型
    print(f"\n正在连接嵌入模型: {embedding_model}")
    embeddings = OllamaEmbeddings(model=embedding_model, base_url=base_url)
    
    while True:
        # 选择阈值
        threshold = select_threshold()
        
        print(f"\n{'='*80}")
        print(f"测试阈值: {threshold}")
        print(f"{'='*80}")
        
        # 创建语义切分器（启用调试模式）
        splitter = SemanticSplitter(
            embeddings=embeddings,
            threshold=threshold,
            max_chunk_size=800,
            debug=True
        )
        
        # 执行切分
        print("正在进行语义切分...")
        chunks = splitter.split(test_text)
        
        # 打印调试信息
        splitter.print_debug_info()
        
        # 保存切分结果到文件（每个chunk单独一个文件）
        save_split_result(file_name, threshold, chunks)
        
        # 询问是否继续测试
        choice = input("\n继续测试其他阈值? (y/n): ").lower()
        if choice != 'y':
            break

if __name__ == "__main__":
    main()
