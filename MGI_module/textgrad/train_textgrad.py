"""
TextGrad: 通过文本梯度优化提示词模板
"""
import os
import sys
import json
import copy
import random
import asyncio
import re
import tiktoken

# 将项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loaders import load_personamem, DataItem
from run_inference import run_async
from meta_prompt import TEMPLATE_LOSS, TEMPLATE_AGGR, TEMPLATE_OPTIM
from evaluators.mcq_evaluator import extract_answer


NO_MEMORY = "No previous memory"


class SafeFormatter(dict):
    """安全的格式化器，未知的占位符会被置为空字符串"""
    def __missing__(self, key):
        return ""


def safe_format(template: str, **kwargs) -> str:
    """安全地格式化模板，缺失的占位符会被置为空字符串"""
    formatter = SafeFormatter(kwargs)
    return template.format_map(formatter)


REQUIRED_PLACEHOLDERS = ["{question}", "{options}", "{memory}", "{chunk}"]

def ensure_placeholders(template: str) -> str:
    """
    确保模板包含必需的占位符，如果缺失则在末尾添加
    
    Args:
        template: 原始模板字符串
    
    Returns:
        包含所有必需占位符的模板
    """
    missing = [ph for ph in REQUIRED_PLACEHOLDERS if ph not in template]
    
    if not missing:
        return template
    
    # 构建缺失占位符的补充部分
    additions = []
    placeholder_labels = {
        "{memory}": "<memory> {memory} </memory>",
        "{chunk}": "<section> {chunk} </section>"
    }
    
    for ph in missing:
        additions.append(placeholder_labels[ph])
    
    # 在模板末尾添加缺失的占位符
    template = template.rstrip() + "\n\n" + "\n\n".join(additions)
    
    print(f"Warning: Added missing placeholders: {missing}")
    return template


def load_train_data(size: str = "32k", train_ids_path: str = None) -> list[DataItem]:
    """
    加载训练数据
    
    Args:
        size: 数据规模
        train_ids_path: 训练集ID文件路径
    
    Returns:
        筛选后的训练数据列表
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "datasets", "PersonaMem")
    
    if train_ids_path is None:
        train_ids_path = os.path.join(data_dir, "question_id_train_all.json")
    
    # 加载所有数据
    items = load_personamem(data_dir, size=size)
    
    # 加载训练集ID
    with open(train_ids_path, "r", encoding="utf-8") as f:
        train_ids = set(json.load(f))
    
    # 筛选训练集
    train_items = [item for item in items if item.question_id in train_ids]
    print(f"Loaded {len(train_items)} training items from {len(items)} total items")
    
    return train_items


def chunk_contexts(items: list[DataItem], num_chunks: int = 4) -> list[list[str]]:
    """
    将每个 item 的 context 分割成 num_chunks 份
    
    Args:
        items: DataItem 列表
        num_chunks: 分块数量
    
    Returns:
        分块后的 context 列表
    """
    encoding = tiktoken.encoding_for_model('gpt-4')
    chunked_contexts = []
    
    for item in items:
        context_str = str(item.context)
        tokens = encoding.encode(context_str)
        tokens_per_chunk = max(1, len(tokens) // num_chunks)
        
        chunks = [tokens[i:i + tokens_per_chunk] for i in range(0, len(tokens), tokens_per_chunk)]
        
        # 合并多余的 chunks
        if len(chunks) > num_chunks:
            chunks[num_chunks - 1].extend(chunks[num_chunks])
            chunks = chunks[:num_chunks]
        
        chunked_strings = [encoding.decode(chunk) for chunk in chunks]
        chunked_contexts.append(chunked_strings)
    
    return chunked_contexts


def forward(step: int, model: str, items: list[DataItem], chunked_contexts: list[list[str]], 
            template_evolve: str, template_final: str, output_dir: str = None):
    """
    前向传播：对每个 item 进行 memory evolve 和 final 回答
    
    Args:
        step: 当前步数
        model: 模型名称
        items: DataItem 列表
        chunked_contexts: 分块后的 context 列表
        template_evolve: evolve 模板
        template_final: final 模板
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    
    num_chunks = len(chunked_contexts[0]) if chunked_contexts else 0
    memory_banks = []
    
    # 多轮 evolve
    for i in range(num_chunks):
        prompts = []
        if i == 0:
            memories = [NO_MEMORY] * len(items)
        
        for item, chunks, memory in zip(items, chunked_contexts, memories):
            prompt = safe_format(
                template_evolve,
                memory=memory,
                chunk=chunks[i] if i < len(chunks) else "",
            )
            prompts.append(prompt)
        
        memories = asyncio.run(run_async(prompts, model))
        memory_banks.append(copy.deepcopy(memories))
    
    # 转置 memory_banks: [num_chunks, num_items] -> [num_items, num_chunks]
    memory_banks = list(map(list, zip(*memory_banks)))
    
    # Final 回答
    final_prompts = []
    for item, memory in zip(items, memories):
        prompt = safe_format(
            template_final,
            memory=memory,
            question=item.question,
            options=item.options or ""
        )
        final_prompts.append(prompt)
    
    final_responses = asyncio.run(run_async(final_prompts, model))
    
    # 保存结果
    result_list = []
    for item, response, memory_bank in zip(items, final_responses, memory_banks):
        result_list.append({
            'question_id': item.question_id,
            'question_type': item.question_type,
            'user_question_or_message': item.question,
            'correct_answer': item.correct_answer,
            'all_options': item.options,
            'model_response': response,
            'memory_bank': memory_bank
        })
    
    output_path = os.path.join(output_dir, f'step{step}_forward.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result_list, f, ensure_ascii=False, indent=4)
    
    print(f"Forward results saved to {output_path}")


def loss(step: int, model: str, template_evolve: str, 
         num_feedback: int = 5, output_dir: str = None):
    """
    损失计算：比较正确和错误样本，生成反馈
    
    Args:
        step: 当前步数
        model: 模型名称
        template_evolve: evolve 模板
        template_final: final 模板
        num_feedback: 反馈对数
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    
    forward_path = os.path.join(output_dir, f'step{step}_forward.json')
    with open(forward_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 计算每个样本的得分
    scored_samples = []
    for sample in data:
        score = extract_answer(sample['model_response'], sample['correct_answer'])
        scored_samples.append((sample, score))
    
    # 分为正确和错误的两类
    correct_samples = [s for s, score in scored_samples if score]
    incorrect_samples = [s for s, score in scored_samples if not score]
    
    print(f"Correct: {len(correct_samples)}, Incorrect: {len(incorrect_samples)}")
    
    # 随机选择正负样本对
    pairs = []
    for _ in range(num_feedback):
        if correct_samples and incorrect_samples:
            correct_sample = random.choice(correct_samples)
            incorrect_sample = random.choice(incorrect_samples)
            pairs.append((correct_sample, incorrect_sample))
    
    # 生成反馈 prompts
    prompts = []
    for correct_sample, incorrect_sample in pairs:
        prompt = safe_format(
            TEMPLATE_LOSS,
            correct_sample=str(correct_sample),
            wrong_sample=str(incorrect_sample),
            template_evolve=template_evolve
        )
        prompts.append(prompt)
    
    responses = asyncio.run(run_async(prompts, model))
    
    # 生成 feedback 列表
    pair_feedbacks = []
    for (correct_sample, incorrect_sample), response in zip(pairs, responses):
        pair_feedbacks.append({
            'correct_sample_question_id': correct_sample['question_id'],
            'incorrect_sample_question_id': incorrect_sample['question_id'],
            'feedback': response
        })
    
    # 合并反馈
    aggr_feedback = aggr(model, pair_feedbacks)
    
    output_path = os.path.join(output_dir, f'step{step}_feedback.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "aggr_feedback": aggr_feedback, 
            "pair_feedbacks": pair_feedbacks
        }, f, ensure_ascii=False, indent=4)
    
    print(f"Feedback saved to {output_path}")


def aggr(model: str, feedback_data: list[dict]) -> str:
    """合并多个反馈为一个统一反馈"""
    feedback_responses = [item['feedback'] for item in feedback_data]
    prompt = safe_format(TEMPLATE_AGGR, feedback_responses="\n\n".join(feedback_responses))
    result = asyncio.run(run_async([prompt], model))
    return result[0]


def optim(step: int, model: str, template_evolve: str, output_dir: str = None):
    """
    优化：根据反馈更新模板
    
    Args:
        step: 当前步数
        model: 模型名称
        template_evolve: 当前 evolve 模板
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    
    feedback_path = os.path.join(output_dir, f'step{step}_feedback.json')
    with open(feedback_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    aggr_feedback = data["aggr_feedback"]
    
    prompt = safe_format(
        TEMPLATE_OPTIM,
        template_evolve=template_evolve,
        feedback=aggr_feedback
    )
    
    result = asyncio.run(run_async([prompt], model))
    updated = result[0]
    
    # 解析新模板
    updated_evolve = updated.split('<template_evolve_new>', 1)[-1].split('</template_evolve_new>', 1)[0]
    
    # 确保包含必需的占位符
    updated_evolve = ensure_placeholders(updated_evolve)
    
    # 追加到 step_prompt.py
    step_prompt_path = os.path.join(output_dir, "step_prompt.py")
    content = open(step_prompt_path, "r", encoding="utf-8").read() if os.path.exists(step_prompt_path) else ""
    content += f'\nTEMPLATE_EVOLVE_STEP{step} = """{updated_evolve}"""\n'
    
    with open(step_prompt_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    print(f"Updated template saved to {step_prompt_path}")
    
    return updated_evolve


def train_step(step: int, model: str, items: list[DataItem], chunked_contexts: list[list[str]],
               template_evolve: str, template_final: str, batch_size: int = 10, 
               num_feedback: int = 5, output_dir: str = None):
    """
    执行一个训练步骤：forward -> loss -> optim
    
    Args:
        step: 当前步数
        model: 模型名称
        items: 全部训练数据
        chunked_contexts: 全部分块 context
        template_evolve: 当前 evolve 模板
        template_final: 当前 final 模板
        batch_size: 每步使用的样本数
        num_feedback: 反馈对数
        output_dir: 输出目录
    
    Returns:
        更新后的 template_evolve
    """
    # 选择当前 batch
    start_idx = (step - batch_size) if step > batch_size else 0
    end_idx = step
    batch_items = items[start_idx:end_idx]
    batch_contexts = chunked_contexts[start_idx:end_idx]
    
    print(f"\n=== Step {step} ===")
    print(f"Using samples {start_idx} to {end_idx}")
    
    # Forward
    print("Running forward...")
    forward(step, model, batch_items, batch_contexts, template_evolve, template_final, output_dir)
    
    # Loss
    print("Computing loss and feedback...")
    loss(step, model, template_evolve, num_feedback, output_dir)
    
    # Optim
    print("Optimizing template...")
    new_evolve = optim(step, model, template_evolve, output_dir)
    
    return new_evolve


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="TextGrad 提示词优化")
    parser.add_argument("--size", type=str, default="32k", help="数据规模")
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct", help="模型名称")
    parser.add_argument("--num_chunks", type=int, default=8, help="context 分块数")
    parser.add_argument("--batch_size", type=int, default=10, help="每步样本数")
    parser.add_argument("--num_feedback", type=int, default=5, help="反馈对数")
    parser.add_argument("--steps", type=int, nargs='+', default=[10, 20, 30, 40, 50,60,70,80,90,100], help="训练步数列表")
    
    args = parser.parse_args()
    
    # 加载训练数据
    print("Loading training data...")
    train_items = load_train_data(size=args.size)
    
    # 分块 context
    print(f"Chunking contexts into {args.num_chunks} chunks...")
    chunked_contexts = chunk_contexts(train_items, num_chunks=args.num_chunks)
    
    # 初始模板
    from meta_prompt import TEMPLATE_EVOLVE, TEMPLATE_FINAL
    current_evolve = TEMPLATE_EVOLVE
    current_final = TEMPLATE_FINAL
    
    # 清空 step_prompt.py
    step_prompt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step_prompt.py")
    with open(step_prompt_path, "w", encoding="utf-8") as f:
        f.write("")
    
    # 训练循环
    for step in args.steps:
        current_evolve = train_step(
            step=step,
            model=args.model,
            items=train_items,
            chunked_contexts=chunked_contexts,
            template_evolve=current_evolve,
            template_final=current_final,
            batch_size=args.batch_size,
            num_feedback=args.num_feedback
        )
    
    print("\nTraining completed!")
