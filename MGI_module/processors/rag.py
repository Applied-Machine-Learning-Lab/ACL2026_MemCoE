from typing import List, Union
import numpy as np
from tqdm import tqdm
from .prompt_template import MCQ_TEMPLATE, OPEN_QA_TEMPLATE


def build_prompts(items, mode: str, processor=None, dataset: str = None):
    prompts = []
    for item in tqdm(items, desc="Building prompts"):
        memory = processor.process(item.question, item.context)
        
        if dataset in {"personabench"}:
            prompt = OPEN_QA_TEMPLATE.format(memory=memory, question=item.question)
        else:
            prompt = MCQ_TEMPLATE.format(question=item.question, options=item.options or "", memory=memory)
        prompts.append(prompt)
    
    return prompts


def process_rag_longcontext(items, mode: str, model: str, dataset: str, run_async, topk: int = 10):
    import asyncio
    
    processor = RAGProcessor(topk=topk) if mode == "rag" else LongContextProcessor()
    prompts = build_prompts(items, mode, processor, dataset)
    print(f"Calling LLM ({model})...")
    return asyncio.run(run_async(prompts, model))


class RAGProcessor:    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", topk: int = 10):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.topk = topk
    
    def retrieve(self, query: str, contexts: List[str]) -> List[str]:
        """
        检索与query最相关的top-k context片段
        
        Args:
            query: 查询问题
            contexts: context片段列表
        
        Returns:
            top-k相关片段列表（按原始顺序排列）
        """
        # 限制topk不超过contexts数量
        k = min(self.topk, len(contexts))
        
        # 计算embeddings
        query_emb = self.model.encode([query])[0]
        context_embs = self.model.encode(contexts)
        
        # 计算余弦相似度
        query_norm = query_emb / np.linalg.norm(query_emb)
        context_norms = context_embs / np.linalg.norm(context_embs, axis=1, keepdims=True)
        similarities = np.dot(context_norms, query_norm)
        
        # 获取top-k索引
        topk_indices = np.argsort(similarities)[-k:][::-1]

        # 按原始顺序返回
        sorted_indices = sorted(topk_indices.tolist())
        return [contexts[i] for i in sorted_indices]

    def process(self, query: str, contexts: List[str]) -> str:
        """
        RAG处理：检索并拼接
        """
        retrieved = self.retrieve(query, contexts)
        return "\n\n".join(retrieved)


class LongContextProcessor:
    def __init__(self):
        import tiktoken
        self.enc = tiktoken.encoding_for_model("gpt-4o-mini")

    def clamp_context(self, context: str, limit: int = 30000) -> str:
        toks = self.enc.encode(context)
        if len(toks) <= limit:
            return context
        # 从开头截断，保留最后limit个token
        toks = toks[-limit:]
        return self.enc.decode(toks)

    def process(self, query: str, contexts: List[str], limit: int = 30000) -> str:
        """
        LongContext处理：拼接并截断
        """
        full_context = "\n\n".join(contexts)
        return self.clamp_context(full_context, limit)
        # return "No Memory"