"""
Semantic Splitter - 语义切分模块

本模块提供基于嵌入模型的智能文本切分功能，
能够根据文本的语义相似度自动确定切分点，
保持上下文的完整性。
"""

import numpy as np
from typing import List, Optional


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    计算两个向量之间的余弦相似度
    
    参数:
        a: 第一个向量
        b: 第二个向量
    
    返回:
        余弦相似度值，范围 [-1, 1]，值越大表示越相似
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def split_by_sentences(text: str) -> List[str]:
    """
    将文本按句子分割
    
    参数:
        text: 待分割的文本
        
    返回:
        句子列表
    """
    sentences = []
    temp = []
    
    for char in text:
        temp.append(char)
        # 遇到句子结束符时切分
        if char in ["。", "！", "？", "\n"]:
            sentence = "".join(temp).strip()
            if sentence:
                sentences.append(sentence)
            temp = []
    
    # 处理最后一个句子
    if temp:
        sentence = "".join(temp).strip()
        if sentence:
            sentences.append(sentence)
    
    return sentences


class SemanticSplitter:
    """
    基于语义相似度的文本切分器
    
    使用嵌入模型计算句子间的语义相似度，
    在语义边界处进行智能切分，保持上下文完整性。
    """
    
    def __init__(
        self,
        embeddings,
        threshold: float = 0.4,
        max_chunk_size: int = 800,
        min_chunk_size: int = 50,
        debug: bool = False
    ):
        """
        初始化语义切分器
        
        参数:
            embeddings: 嵌入模型实例（需支持 embed_documents 方法）
            threshold: 语义相似度阈值，低于此值则切分，范围 [0, 1]，默认0.55
            max_chunk_size: 最大chunk字符数，默认800
            min_chunk_size: 最小chunk字符数，默认50
            debug: 是否启用调试模式，启用后会缓存切分过程信息
        """
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.debug = debug
        # 调试缓存
        self.debug_info = {
            "sentences": [],
            "similarities": [],
            "split_points": [],
            "chunks_info": []
        }
    
    def split(self, text: str) -> List[str]:
        """
        对文本进行语义切分（使用聚类算法 - 方法2优化版）
        
        算法原理：
        1. 按句子分割文本
        2. 维护当前chunk的文本内容
        3. 每次考虑加入新句子时，重新调用模型计算加入前后的chunk向量
        4. 比较两个向量的相似度（语义变化程度）
        5. 如果相似度高于阈值（语义变化小），则加入；否则开新chunk
        
        关键改进：
        - 不使用向量平均，每次都重新调用模型计算整个chunk的向量
        - 避免"稀释效应"：chunk越长，单个句子的影响不会变小
        
        参数:
            text: 待切分的文本
            
        返回:
            切分后的chunk列表
        """
        # 重置调试缓存
        if self.debug:
            self.debug_info = {
                "sentences": [],
                "similarities": [],
                "split_points": [],
                "chunks_info": []
            }
        
        if not text or not text.strip():
            return []
        
        # 第一步：按句子分割
        sentences = split_by_sentences(text)
        
        # 缓存句子信息
        if self.debug:
            self.debug_info["sentences"] = [
                {"index": i, "text": s, "length": len(s)}
                for i, s in enumerate(sentences)
            ]
        
        if not sentences:
            return [text[:self.max_chunk_size]]
        
        # 如果只有一个句子，直接返回
        if len(sentences) == 1:
            if self.debug:
                self.debug_info["chunks_info"] = [
                    {"index": 0, "sentence_indices": [0], "length": len(sentences[0]), "text": sentences[0]}
                ]
            return [sentences[0]]
        
        # 第三步：基于聚类算法进行切分（方法2优化版：每次重新计算chunk向量）
        chunks = []
        # 当前chunk的句子列表
        current_chunk_sentences = [sentences[0]]
        # 当前chunk的字符长度
        current_length = len(sentences[0])
        # 当前chunk的句子索引
        current_sentence_indices = [0]
        
        # 计算当前chunk的向量（重新调用模型）
        try:
            current_chunk_text = "".join(current_chunk_sentences)
            current_chunk_embedding = np.array(self.embeddings.embed_documents([current_chunk_text])[0])
        except Exception as e:
            # 如果嵌入模型调用失败，回退到规则切分
            return self._fallback_split(text)
        
        # 相似度记录
        similarities = []
        
        for i in range(1, len(sentences)):
            sentence_length = len(sentences[i])
            
            # 构建加入新句子后的chunk文本
            new_chunk_sentences = current_chunk_sentences + [sentences[i]]
            new_chunk_text = "".join(new_chunk_sentences)
            new_length = current_length + sentence_length
            
            # 判断是否超过最大长度
            if new_length > self.max_chunk_size:
                # 超过长度限制，必须切分
                chunk_text = "".join(current_chunk_sentences)
                
                if self.debug:
                    self.debug_info["split_points"].append({
                        "position": i-1,
                        "reason": f"当前chunk长度 {current_length} + 新句子长度 {sentence_length} > 最大长度 {self.max_chunk_size}",
                        "semantic_change": None,
                        "chunk_before_split_length": current_length
                    })
                    self.debug_info["chunks_info"].append({
                        "index": len(chunks),
                        "sentence_indices": current_sentence_indices.copy(),
                        "length": len(chunk_text),
                        "text": chunk_text[:100] + "..." if len(chunk_text) > 100 else chunk_text
                    })
                
                chunks.append(chunk_text)
                
                # 开始新的chunk
                current_chunk_sentences = [sentences[i]]
                current_length = sentence_length
                current_sentence_indices = [i]
                
                # 计算新chunk的向量
                try:
                    current_chunk_text = "".join(current_chunk_sentences)
                    current_chunk_embedding = np.array(self.embeddings.embed_documents([current_chunk_text])[0])
                except Exception as e:
                    return self._fallback_split(text)
                
                continue
            
            # 方法2优化版：重新调用模型计算加入后的chunk向量
            try:
                # 加入前的chunk向量（已缓存）
                embedding_before = current_chunk_embedding
                # 加入后的chunk向量（重新计算）
                embedding_after = np.array(self.embeddings.embed_documents([new_chunk_text])[0])
                # 计算语义变化：加入前后的向量相似度
                sim = cosine_similarity(embedding_before, embedding_after)
            except Exception as e:
                # 如果嵌入模型调用失败，回退到规则切分
                return self._fallback_split(text)
            
            similarities.append({
                "sentence_index": i,
                "chunk_index": len(chunks),
                "similarity": sim,
                "threshold": self.threshold,
                "below_threshold": sim < self.threshold,
                "description": "加入新句子后的语义变化（重新计算）"
            })
            
            # 判断是否需要切分
            needs_split = False
            split_reason = ""
            
            # 条件：语义变化太大（相似度低于阈值）
            if sim < self.threshold:
                needs_split = True
                split_reason = f"加入新句子后语义变化较大，相似度 {sim:.4f} < 阈值 {self.threshold}"
            
            if needs_split:
                # 进行切分：保存当前chunk
                chunk_text = "".join(current_chunk_sentences)
                
                # 缓存切分点信息
                if self.debug:
                    self.debug_info["split_points"].append({
                        "position": i-1,
                        "reason": split_reason,
                        "semantic_change": sim,
                        "chunk_before_split_length": current_length
                    })
                    self.debug_info["chunks_info"].append({
                        "index": len(chunks),
                        "sentence_indices": current_sentence_indices.copy(),
                        "length": len(chunk_text),
                        "text": chunk_text[:100] + "..." if len(chunk_text) > 100 else chunk_text
                    })
                
                chunks.append(chunk_text)
                
                # 开始新的chunk
                current_chunk_sentences = [sentences[i]]
                current_length = sentence_length
                current_sentence_indices = [i]
                
                # 计算新chunk的向量
                try:
                    current_chunk_text = "".join(current_chunk_sentences)
                    current_chunk_embedding = np.array(self.embeddings.embed_documents([current_chunk_text])[0])
                except Exception as e:
                    return self._fallback_split(text)
            else:
                # 合并到当前chunk
                current_chunk_sentences.append(sentences[i])
                current_length += sentence_length
                current_sentence_indices.append(i)
                
                # 更新当前chunk的向量（使用重新计算的向量）
                current_chunk_embedding = embedding_after
        
        # 添加最后一个chunk
        if current_chunk_sentences:
            chunk_text = "".join(current_chunk_sentences)
            if self.debug:
                self.debug_info["chunks_info"].append({
                    "index": len(chunks),
                    "sentence_indices": current_sentence_indices.copy(),
                    "length": len(chunk_text),
                    "text": chunk_text[:100] + "..." if len(chunk_text) > 100 else chunk_text
                })
            chunks.append(chunk_text)
        
        # 缓存相似度信息
        if self.debug:
            self.debug_info["similarities"] = similarities
        
        # 后处理：合并太短的相邻chunk
        result = self._merge_short_chunks(chunks)
        
        # 更新最终chunk信息
        if self.debug:
            self.debug_info["final_chunks"] = [
                {"index": i, "length": len(c), "text": c[:100] + "..." if len(c) > 100 else c}
                for i, c in enumerate(result)
            ]
        
        return result
    
    def print_debug_info(self) -> None:
        """
        打印调试信息，展示切分过程和结果（方法2）
        """
        if not self.debug:
            print("未启用调试模式，请在初始化时设置 debug=True")
            return
        
        info = self.debug_info
        print("=" * 80)
        print("语义切分调试信息（聚类算法 - 方法2）")
        print("=" * 80)
        
        # 打印句子列表
        print("\n[1] 句子分割结果:")
        print("-" * 60)
        for s in info["sentences"]:
            print(f"  句子{s['index']}: {s['text'][:60]}{'...' if len(s['text']) > 60 else ''} (长度: {s['length']})")
        
        # 打印语义变化信息（加入新句子前后的相似度变化）
        print("\n[2] 加入新句子后的语义变化:")
        print("-" * 60)
        for sim in info["similarities"]:
            status = "✗ 切分" if sim["below_threshold"] else "✓ 加入"
            print(f"  句子{sim['sentence_index']} → Chunk{sim['chunk_index']}: 语义变化相似度 {sim['similarity']:.4f} (阈值: {sim['threshold']}) [{status}]")
        
        # 打印切分点
        print("\n[3] 切分点:")
        print("-" * 60)
        if info["split_points"]:
            for i, split in enumerate(info["split_points"]):
                print(f"  切分点{i+1}: 在句子{split['position']}之后切分")
                print(f"      原因: {split['reason']}")
                semantic_change = split.get('semantic_change', split.get('similarity', None))
                if semantic_change is not None:
                    print(f"      语义变化: {semantic_change:.4f}")
                else:
                    print(f"      语义变化: 未计算（长度限制切分）")
        else:
            print("  无切分点（所有句子合并为一个chunk）")
        
        # 打印最终chunk
        print("\n[4] 最终切分结果:")
        print("-" * 60)
        for chunk in info["final_chunks"]:
            print(f"  Chunk {chunk['index']}: 长度={chunk['length']}")
            print(f"      内容: {chunk['text']}")
        print("\n" + "=" * 80)
    
    def _fallback_split(self, text: str) -> List[str]:
        """
        回退切分策略：基于标点和长度的规则切分
        
        参数:
            text: 待切分的文本
            
        返回:
            切分后的chunk列表
        """
        separators = ["\n\n", "\n", "。", "！", "？", ";", "；", "、", ","]
        chunks = []
        remaining = text
        
        while remaining:
            if len(remaining) <= self.max_chunk_size:
                chunks.append(remaining)
                break
            
            # 尝试在分隔符处切分
            split_pos = -1
            for sep in separators:
                pos = remaining.rfind(sep, 0, self.max_chunk_size)
                if pos != -1:
                    split_pos = pos + len(sep)
                    break
            
            if split_pos == -1:
                # 找不到分隔符，直接按长度切分
                split_pos = self.max_chunk_size
            
            chunks.append(remaining[:split_pos])
            remaining = remaining[split_pos:].strip()
        
        return chunks
    
    def _merge_short_chunks(self, chunks: List[str]) -> List[str]:
        """
        合并太短的相邻chunk
        
        参数:
            chunks: 原始chunk列表
            
        返回:
            合并后的chunk列表
        """
        if len(chunks) < 2:
            return chunks
        
        merged = [chunks[0]]
        
        for chunk in chunks[1:]:
            last = merged[-1]
            
            # 如果最后一个chunk和当前chunk都太短，合并它们
            if len(last) < self.min_chunk_size and len(chunk) < self.min_chunk_size:
                merged[-1] = last + chunk
            else:
                merged.append(chunk)
        
        return merged


# 便捷函数
def semantic_split(
    text: str,
    embeddings,
    threshold: float = 0.55,
    max_chunk_size: int = 800
) -> List[str]:
    """
    便捷函数：对文本进行语义切分
    
    参数:
        text: 待切分的文本
        embeddings: 嵌入模型实例
        threshold: 语义相似度阈值
        max_chunk_size: 最大chunk字符数
        
    返回:
        切分后的chunk列表
    """
    splitter = SemanticSplitter(
        embeddings=embeddings,
        threshold=threshold,
        max_chunk_size=max_chunk_size
    )
    return splitter.split(text)