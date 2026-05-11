"""
Semantic Splitter - Markdown结构切分模块

本模块提供 Markdown 结构感知的文本切分功能，
按标题、段落、代码块等结构顺序打包，并控制最大 chunk 长度。
"""

import re
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class TextBlock:
    """A structural unit used before semantic merging."""

    text: str
    kind: str


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    计算两个向量之间的余弦相似度
    
    参数:
        a: 第一个向量
        b: 第二个向量
    
    返回:
        余弦相似度值，范围 [-1, 1]，值越大表示越相似
    """
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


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


def split_long_text(text: str, max_size: int) -> List[str]:
    """
    Split text by natural separators while preserving as much structure as possible.
    """
    if len(text) <= max_size:
        return [text]

    separators = ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", ";", "，", ",", "、"]
    chunks = []
    remaining = text.strip()

    while len(remaining) > max_size:
        split_pos = -1
        for sep in separators:
            pos = remaining.rfind(sep, 0, max_size)
            if pos >= max_size * 0.35:
                split_pos = pos + len(sep)
                break

        if split_pos == -1:
            split_pos = max_size

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


class SemanticSplitter:
    """
    Markdown 结构感知文本切分器
    
    优先按 Markdown 结构组织内容，并在最大长度内顺序打包，
    保持标题、段落、代码块的可读性。
    """
    
    def __init__(
        self,
        embeddings=None,
        threshold: float = 0.4,
        max_chunk_size: int = 800,
        min_chunk_size: int = 50,
        chunk_overlap: int = 0,
        debug: bool = False
    ):
        """
        初始化结构切分器
        
        参数:
            embeddings: 保留给旧调用兼容，结构切分模式不会使用
            threshold: 保留给旧调用兼容，结构切分模式不会使用
            max_chunk_size: 最大chunk字符数，默认800
            min_chunk_size: 最小chunk字符数，默认50
            chunk_overlap: 相邻chunk之间保留的上下文重叠字符数，默认0
            debug: 是否启用调试模式，启用后会缓存切分过程信息
        """
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = max(0, chunk_overlap)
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
        对文本进行结构感知切分
        
        算法原理：
        1. 先按 Markdown 结构、段落、代码块切成结构块
        2. 顺序聚合结构块，尽量打包到 max_chunk_size 以内
        3. 对没有明显结构或超长块，退化为自然分隔符切分
        4. 后处理短块、长块和可选 overlap
        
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
        
        blocks = self._split_structural_blocks(text)

        if self.debug:
            self.debug_info["sentences"] = [
                {"index": i, "text": b.text, "length": len(b.text), "kind": b.kind}
                for i, b in enumerate(blocks)
            ]

        if not blocks:
            return split_long_text(text, self.max_chunk_size)

        chunks = self._pack_blocks_by_length(blocks)
        result = self._post_process_chunks(chunks)
        result = self._add_overlap(result)

        if self.debug:
            self.debug_info["final_chunks"] = [
                {"index": i, "length": len(c), "text": c[:100] + "..." if len(c) > 100 else c}
                for i, c in enumerate(result)
            ]

        return result

    def _split_structural_blocks(self, text: str) -> List[TextBlock]:
        """
        Split Markdown-like text into structural blocks while preserving newlines.
        """
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.splitlines(keepends=True)
        blocks: List[TextBlock] = []
        paragraph: List[str] = []
        fence: List[str] = []
        in_fence = False
        fence_marker = ""

        def append_block(raw_text: str, kind: str) -> None:
            block_text = raw_text.strip()
            if not block_text:
                return
            for part in split_long_text(block_text, self.max_chunk_size):
                blocks.append(TextBlock(part, kind))

        def flush_paragraph() -> None:
            if paragraph:
                append_block("".join(paragraph), "paragraph")
                paragraph.clear()

        for line in lines:
            stripped = line.strip()
            lstripped = line.lstrip()

            if in_fence:
                fence.append(line)
                if lstripped.startswith(fence_marker):
                    append_block("".join(fence), "code")
                    fence.clear()
                    in_fence = False
                    fence_marker = ""
                continue

            if lstripped.startswith("```") or lstripped.startswith("~~~"):
                flush_paragraph()
                in_fence = True
                fence_marker = lstripped[:3]
                fence = [line]
                continue

            if not stripped:
                flush_paragraph()
                continue

            if re.match(r"^\s{0,3}#{1,6}\s+", line):
                flush_paragraph()
                append_block(line, "heading")
                continue

            if re.match(r"^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$", line):
                flush_paragraph()
                append_block(line, "divider")
                continue

            paragraph.append(line)

        if in_fence and fence:
            append_block("".join(fence), "code")
        flush_paragraph()

        return blocks

    def _pack_blocks_by_length(self, blocks: List[TextBlock]) -> List[str]:
        chunks: List[str] = []
        current_blocks: List[TextBlock] = []
        current_indices: List[int] = []
        heading_stack: List[TextBlock] = []

        for index, block in enumerate(blocks):
            if block.kind == "divider":
                continue

            if block.kind == "heading":
                self._update_heading_stack(heading_stack, block)

            if not current_blocks:
                current_blocks = [block]
                current_indices = [index]
                continue

            current_text = self._join_blocks(current_blocks)
            candidate_text = self._join_blocks(current_blocks + [block])

            if len(candidate_text) > self.max_chunk_size:
                if self.debug:
                    self.debug_info["split_points"].append({
                        "position": current_indices[-1],
                        "reason": f"加入块{index}后长度 {len(candidate_text)} > 最大长度 {self.max_chunk_size}",
                        "semantic_change": None,
                        "chunk_before_split_length": len(current_text)
                    })
                self._append_debug_chunk(chunks, current_indices, current_text)
                chunks.append(current_text)
                current_blocks = self._contextual_start_blocks(block, heading_stack)
                current_indices = [-1] * (len(current_blocks) - 1) + [index]
            else:
                current_blocks.append(block)
                current_indices.append(index)

        if current_blocks:
            current_text = self._join_blocks(current_blocks)
            self._append_debug_chunk(chunks, current_indices, current_text)
            chunks.append(current_text)

        return chunks

    def _update_heading_stack(self, heading_stack: List[TextBlock], block: TextBlock) -> None:
        level = self._heading_level(block.text)
        if level == 0:
            return

        heading_stack[:] = [
            heading for heading in heading_stack
            if self._heading_level(heading.text) < level
        ]
        heading_stack.append(block)

    def _heading_level(self, text: str) -> int:
        match = re.match(r"^\s{0,3}(#{1,6})\s+", text)
        return len(match.group(1)) if match else 0

    def _contextual_start_blocks(
        self,
        block: TextBlock,
        heading_stack: List[TextBlock]
    ) -> List[TextBlock]:
        if block.kind == "heading":
            return [block]

        context_blocks = [TextBlock(heading.text, heading.kind) for heading in heading_stack]
        candidate = self._join_blocks(context_blocks + [block])
        if context_blocks and len(candidate) <= self.max_chunk_size:
            return context_blocks + [block]

        return [block]

    def _join_blocks(self, blocks: List[TextBlock]) -> str:
        return "\n\n".join(block.text.strip() for block in blocks if block.text.strip()).strip()

    def _append_debug_chunk(self, chunks: List[str], block_indices: List[int], text: str) -> None:
        if not self.debug:
            return
        self.debug_info["chunks_info"].append({
            "index": len(chunks),
            "sentence_indices": block_indices.copy(),
            "length": len(text),
            "text": text[:100] + "..." if len(text) > 100 else text
        })

    def _post_process_chunks(self, chunks: List[str]) -> List[str]:
        expanded: List[str] = []
        for chunk in chunks:
            expanded.extend(split_long_text(chunk, self.max_chunk_size))

        return self._merge_short_chunks(expanded)

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        if self.chunk_overlap <= 0 or len(chunks) < 2:
            return chunks

        overlapped = [chunks[0]]
        for previous, chunk in zip(chunks, chunks[1:]):
            overlap = self._tail_overlap(previous)
            if overlap and not chunk.startswith(overlap):
                overlapped.append(f"{overlap}\n\n{chunk}")
            else:
                overlapped.append(chunk)
        return overlapped

    def _tail_overlap(self, text: str) -> str:
        if len(text) <= self.chunk_overlap:
            return text

        tail = text[-self.chunk_overlap:]
        for sep in ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? "):
            pos = tail.find(sep)
            if pos != -1 and pos + len(sep) < len(tail):
                return tail[pos + len(sep):].strip()
        return tail.strip()
    
    def print_debug_info(self) -> None:
        """
        打印调试信息，展示切分过程和结果
        """
        if not self.debug:
            print("未启用调试模式，请在初始化时设置 debug=True")
            return
        
        info = self.debug_info
        print("=" * 80)
        print("结构切分调试信息（Markdown结构块 + 长度装箱）")
        print("=" * 80)
        
        # 打印结构块列表
        print("\n[1] 结构块分割结果:")
        print("-" * 60)
        for s in info["sentences"]:
            kind = s.get("kind", "text")
            print(f"  块{s['index']}[{kind}]: {s['text'][:60]}{'...' if len(s['text']) > 60 else ''} (长度: {s['length']})")
        
        # 打印打包策略
        print("\n[2] 打包策略:")
        print("-" * 60)
        print(f"  按结构块顺序打包，超过 {self.max_chunk_size} 字符前切分；不使用语义阈值。")
        
        # 打印切分点
        print("\n[3] 切分点:")
        print("-" * 60)
        if info["split_points"]:
            for i, split in enumerate(info["split_points"]):
                print(f"  切分点{i+1}: 在块{split['position']}之后切分")
                print(f"      原因: {split['reason']}")
                semantic_change = split.get('semantic_change', split.get('similarity', None))
                if semantic_change is not None:
                    print(f"      相似度: {semantic_change:.4f}")
                else:
                    print(f"      相似度: 未计算（结构模式）")
        else:
            print("  无切分点（所有结构块合并为一个chunk）")
        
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
        return self._merge_short_chunks(split_long_text(text, self.max_chunk_size))
    
    def _merge_short_chunks(self, chunks: List[str]) -> List[str]:
        """
        合并太短的相邻chunk
        
        参数:
            chunks: 原始chunk列表
            
        返回:
            合并后的chunk列表
        """
        normalized = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
        if len(normalized) < 2:
            return normalized

        merged: List[str] = []
        i = 0
        while i < len(normalized):
            chunk = normalized[i]

            if len(chunk) >= self.min_chunk_size:
                merged.append(chunk)
                i += 1
                continue

            if merged and len(merged[-1]) + len(chunk) + 2 <= self.max_chunk_size:
                merged[-1] = f"{merged[-1]}\n\n{chunk}"
                i += 1
                continue

            if i + 1 < len(normalized) and len(chunk) + len(normalized[i + 1]) + 2 <= self.max_chunk_size:
                normalized[i + 1] = f"{chunk}\n\n{normalized[i + 1]}"
                i += 1
                continue

            merged.append(chunk)
            i += 1

        return merged


# 便捷函数
def semantic_split(
    text: str,
    embeddings=None,
    threshold: float = 0.4,
    max_chunk_size: int = 800,
    chunk_overlap: int = 0
) -> List[str]:
    """
    便捷函数：对文本进行结构切分
    
    参数:
        text: 待切分的文本
        embeddings: 保留给旧调用兼容，结构切分模式不会使用
        threshold: 保留给旧调用兼容，结构切分模式不会使用
        max_chunk_size: 最大chunk字符数
        chunk_overlap: 相邻chunk之间保留的上下文重叠字符数
        
    返回:
        切分后的chunk列表
    """
    splitter = SemanticSplitter(
        embeddings=embeddings,
        threshold=threshold,
        max_chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split(text)
