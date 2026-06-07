import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm

from loaders import load_personamem, load_implicitpersona, load_personabench, load_prefeval, DataItem
from processors import MemoryProcessor, process_rag_longcontext
from async_llm import run_async as run_async_openai
from async_vllm import process_multiple_items as run_async_vllm

def is_openai_model(model: str) -> bool:
    model_lower = model.lower()
    return any(model_lower.startswith(prefix) for prefix in ("gpt-", "o1-", "o3-", "claude-", "gemini-"))

def run_async(prompts, model):
    if is_openai_model(model):
        return run_async_openai(prompts, model)
    else:
        return run_async_vllm(prompts, model)

def build_results(items, responses, dataset: str):
    """构建结果列表"""
    results = []
    for item, response in zip(items, responses):
        result = {
            "question_id": item.question_id,
            "user_question_or_message": item.question,
            "correct_answer": item.correct_answer,
            "model_response": response or "",
        }
        # 添加可选字段
        if item.question_type:
            result["question_type"] = item.question_type
        if item.topic:
            result["topic"] = item.topic
        if item.persona_id:
            result["persona_id"] = item.persona_id
        if item.extra.get("difficulty"):
            result["difficulty"] = item.extra["difficulty"]
        
        results.append(result)
    
    return results


def get_output_path(args):
    """生成输出文件路径"""
    model_name = args.model.split("/")[-1]  # 处理路径形式的模型名
    
    # 根据数据集构建子目录
    if args.dataset in ("personamem", "implicitpersona"):
        subdir = f"size_{args.size}"
    elif args.dataset == "personabench":
        subdir = f"noise_{args.noise}"
    elif args.dataset == "prefeval":
        subdir = f"{args.pref_form}_inter_turns_{args.inter_turns}"
        
    # 生成文件名
    if args.mode == "rag":
        filename = f"rag_top{args.topk}_{model_name}.json"
    elif args.mode == "memory":
        template_suffix = f"_step{args.template_step}" if args.template_step else ""
        filename = f"memory_chunks{args.num_chunks}{template_suffix}_{model_name}.json"
    else:
        filename = f"longcontext_{model_name}.json"
    
    return Path(args.output_dir) / args.dataset / subdir / filename


def main():
    parser = argparse.ArgumentParser(description="统一推理入口")
    parser.add_argument("--dataset", type=str, required=True, choices=["personamem", "implicitpersona", "personabench", "prefeval"],help="数据集名称")
    parser.add_argument("--mode", type=str, default="rag", choices=["rag", "longcontext", "memory"],help="推理模式")
    parser.add_argument("--num_chunks", type=int, default=8, help="Memory模式的分块数量")
    parser.add_argument("--topk", type=int, default=10, help="RAG检索top-k")
    parser.add_argument("--size", type=str, default="32k", help="数据规模（用于PersonaMem/ImplicitPersona）")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM模型名称")
    parser.add_argument("--output_dir", type=str, default="results", help="输出目录")
    
    # 数据集特定参数
    parser.add_argument("--community_ids", type=str, default="community_0,community_1", help="PersonaBench社区ID（逗号分隔）")
    parser.add_argument("--noise", type=str, default="0.0", help="PersonaBench噪声等级")
    parser.add_argument("--num_people", type=int, default=3, help="PersonaBench每个社区评估的人数（数据集只有前3人有完整数据）")
    parser.add_argument("--pref_form", type=str, default="explicit", choices=["explicit", "implicit"], help="PrefEval偏好形式")
    parser.add_argument("--inter_turns", type=int, default=0, help="PrefEval插入的无关对话轮数")
    
    # TextGrad 优化模板参数
    parser.add_argument("--template_step", type=int, default=None, help="使用TextGrad优化后的模板步数（如10, 20, 30等）")
    
    # Memory模式的context处理方式
    parser.add_argument("--context", type=str, default="rag", choices=["rag", "longcontext"], help="Memory模式下的context处理方式：rag（检索）或longcontext（全文）")
    
    args = parser.parse_args()
    
    # 设置数据目录
    base_dir = Path(__file__).parent / "datasets"
    data_dirs = {
        "personamem": base_dir / "PersonaMem",
        "implicitpersona": base_dir / "ImplicitPersona",
        "personabench": base_dir / "PersonaBench" / "eval_data" / "eval_data_v1",
        "prefeval": base_dir / "PrefEval",
    }
    
    print(f"Dataset: {args.dataset}")
    print(f"Mode: {args.mode}")
    print(f"Model: {args.model}")
    print(f"context: {args.context}")

    # 加载数据
    print("Loading data...")
    data_dir = str(data_dirs[args.dataset])
    
    if args.dataset == "personamem":
        items = load_personamem(data_dir, size=args.size)
    elif args.dataset == "implicitpersona":
        items = load_implicitpersona(data_dir, size=args.size)
    elif args.dataset == "personabench":
        community_ids = [c.strip() for c in args.community_ids.split(",")]
        items = load_personabench(data_dir, community_ids=community_ids, noise=args.noise, num_people=args.num_people)
    elif args.dataset == "prefeval":
        items = load_prefeval(data_dir, pref_form=args.pref_form, inter_turns=args.inter_turns)
    print(f"Loaded {len(items)} items")
    
    # 根据模式执行推理
    is_openqa = args.dataset in {"personabench"}
    
    if args.mode == "memory":
        # 加载优化后的模板（如果指定）
        evolve_template = None
        final_template = None
        if args.template_step:
            from textgrad import step_prompt
            evolve_template = getattr(step_prompt, f"TEMPLATE_EVOLVE_STEP{args.template_step}")
            final_template = getattr(step_prompt, f"TEMPLATE_FINAL_STEP{args.template_step}")
            print(f"Using optimized templates from step {args.template_step}")
        
        memory_processor = MemoryProcessor(
            num_chunks=args.num_chunks,
            evolve_template=evolve_template,
            final_template=final_template
        )
        responses = memory_processor.process(items, args.model, args.dataset, run_async, is_openqa, context_mode=args.context)
    else:
        responses = process_rag_longcontext(items, args.mode, args.model, args.dataset, run_async, args.topk)
    
    
    # 构建结果
    results = build_results(items, responses, args.dataset)
    # 保存结果
    output_path = get_output_path(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"Total: {len(results)} items. Results saved to {output_path}")


if __name__ == "__main__":
    main()

