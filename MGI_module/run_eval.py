"""统一评估入口"""
import argparse
from pathlib import Path

from evaluators import (
    evaluate_personamem,
    evaluate_implicitpersona,
    evaluate_personabench,
    evaluate_prefeval
)

# 评估器映射
EVALUATORS = {
    "personamem": evaluate_personamem,
    "implicitpersona": evaluate_implicitpersona,
    "personabench": evaluate_personabench,
    "prefeval": evaluate_prefeval,
}


def infer_dataset_from_file(result_file: str) -> str:
    """从结果文件路径中推断数据集名称"""

def main():
    parser = argparse.ArgumentParser(description="统一评估入口")
    parser.add_argument("--result_file", type=str, required=True,help="结果JSON文件路径")
    
    args = parser.parse_args()
    
    # 从文件路径自动推断数据集类型
    dataset = None
    for dataset_name in EVALUATORS.keys():
        if dataset_name in args.result_file.lower():
            dataset = dataset_name
            break

    print()
    print(f"Result file: {args.result_file}")
    
    
    evaluator = EVALUATORS[dataset]
    results = evaluator(args.result_file)


if __name__ == "__main__":
    main()

