import asyncio
import tiktoken
from tqdm import tqdm

NO_MEMORY = "No previous memory"

# Evolve 模板：逐步更新 memory
# TEMPLATE_EVOLVE = """
# You are given some new memory, and previous user conversions. Read the new section and update the user memory by prioritizing relevant information that aligns with the user's preferences and experiences.

# <memory> {memory} </memory>

# <section> {chunk} </section>

# Updated user memory:
# """


TEMPLATE_EVOLVE = """
You are given a question with options, some new memory, and previous user memory. Read the new section and update
the user memory by prioritizing recent and relevant information that aligns with the user’s preferences and experiences.

<memory> {memory} </memory>

<section> {chunk} </section>

Update rules:
- Evidence-bound: Extract candidate memory items from chunk. Every stored item must be directly supported by chunk.
- Relevance & stability: Store long-term preferences, stable facts, recurring habits, long-term goals, and interaction preferences. Do not store one-off details (e.g., transient locations, momentary moods) unless explicitly stated as long-term.
- Conflict handling: If new info contradicts existing memory, prefer the most recent supported info as active, and mark the older one as deprecated with a short reason.
- Privacy: Do NOT store highly sensitive or uniquely identifying data (exact address, account credentials, financial/medical specifics, etc.).
- No domain bias: Do not assume any specific hobbies or interests unless stated in chunk.
- If chunk contains explicit user corrections/ratings about previous outputs, store them under "interaction_feedback". Otherwise, do not create feedback entries.
- Merge into a structured memory profile. Keep it concise, non-redundant, and internally consistent.
"""


# MCQ模板（PersonaMem, ImplicitPersona, PrefEval）
TEMPLATE_FINAL = """
You are presented with a question and its corresponding options. Find the most appropriate option to the question based on user preference in memory and give your final answer (a), (b), (c), or (d).  Put the answer in \\boxed{{}}.

<question> {question} </question> 

<options> {options} </options>

<memory> {memory} </memory>

Your answer:
"""

# 开放式问答模板（PersonaBench）
TEMPLATE_FINAL_OPEN = """
You are provided with the following relevant information about a user:

<memory> {memory} </memory>

Answer the question below as directly and concisely as possible, using only the name(s) of the relevant entity or entities. Avoid adding any extra words or explanations.

<question> {question} </question>

Your answer:
"""


class MemoryProcessor:
    """分块记忆处理器"""
    
    def __init__(self, num_chunks: int = 4, topk: int = 10, evolve_template: str = None, final_template: str = None, final_template_open: str = None):
        from .rag import RAGProcessor
        self.num_chunks = num_chunks
        self.topk = topk
        self.rag_processor = RAGProcessor(topk=topk)
        self.evolve_template = evolve_template or TEMPLATE_EVOLVE
        self.final_template = final_template or TEMPLATE_FINAL
        self.final_template_open = final_template_open or TEMPLATE_FINAL_OPEN
        self.encoding = tiktoken.encoding_for_model('gpt-4')
    
    def chunk_context(self, context: list[str]) -> list[str]:
        """将 context 列表转成字符串后分割成 num_chunks 份"""
        context_str = str(context)
        tokens = self.encoding.encode(context_str)
        tokens_per_chunk = max(1, len(tokens) // self.num_chunks)
        
        chunks = [tokens[i:i + tokens_per_chunk] for i in range(0, len(tokens), tokens_per_chunk)]
        
        # 合并多余的 chunks
        if len(chunks) > self.num_chunks:
            chunks[self.num_chunks - 1].extend(chunks[self.num_chunks])
            chunks = chunks[:self.num_chunks]
        
        return [self.encoding.decode(chunk) for chunk in chunks]
    
    def process(self, items, model: str, dataset: str, run_async_fn, is_openqa: bool = False, context_mode: str = "rag") -> list[str]:
        """
        处理所有 items，返回最终响应列表
        
        Args:
            items: DataItem 列表
            model: 模型名称
            dataset: 数据集名称
            run_async_fn: 异步 LLM 调用函数
            is_openqa: 是否为开放式问答
            context_mode: context处理方式，"rag"（检索）或"longcontext"（全文）
            
        Returns:
            responses: 模型输出列表
        """
        # 1. 根据 context_mode 处理 context
        if context_mode == "rag":
            print(f"Retrieving top-{self.topk} relevant contexts...")
            retrieved_contexts = []
            for item in tqdm(items, desc="Retrieving"):
                retrieved = self.rag_processor.retrieve(item.question, item.context)
                retrieved_contexts.append(retrieved)
        else:  # longcontext
            print("Using full longcontext (no retrieval)...")
            retrieved_contexts = []
            for item in tqdm(items, desc="Processing"):
                # 直接使用完整的 context
                retrieved_contexts.append(item.context)
        
        # 2. 分割检索后的 contexts
        print(f"Chunking contexts into {self.num_chunks} chunks...")
        chunked_contexts = []
        for retrieved in tqdm(retrieved_contexts, desc="Chunking"):
            chunks = self.chunk_context(retrieved)
            chunked_contexts.append(chunks)
        
        # 3. 多轮 Evolve 调用
        print(f"Running {self.num_chunks} evolve rounds...")
        memories = [NO_MEMORY] * len(items)
        
        for i in range(self.num_chunks):
            print(f"  Round {i + 1}/{self.num_chunks}...")
            prompts = []
            for item, chunks, memory in zip(items, chunked_contexts, memories):
                # 确保有足够的 chunks
                chunk = chunks[i] if i < len(chunks) else ""
                prompt = self.evolve_template.format(
                    memory=memory,
                    chunk=chunk
                )
                prompts.append(prompt)
            
            memories = asyncio.run(run_async_fn(prompts, model))
        
        # 4. Final 调用
        print("Running final round...")
        final_prompts = []
        template = self.final_template_open if is_openqa else self.final_template
        
        for item, memory in zip(items, memories):
            prompt = template.format(
                question=item.question,
                options=item.options or "",
                memory=memory or NO_MEMORY
            )
            final_prompts.append(prompt)
        
        responses = asyncio.run(run_async_fn(final_prompts, model))
        return responses

