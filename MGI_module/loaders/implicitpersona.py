"""ImplicitPersona数据集加载器"""
import csv
import json
import ast
import random
from pathlib import Path
from typing import List
from .base import DataItem, group_messages_by_turn, print_context_stats


def load_chat_history(chat_history_path: str) -> List[dict]:
    """加载chat_history JSON文件"""
    try:
        with open(chat_history_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, dict) and 'chat_history' in data:
                return data['chat_history']
            elif isinstance(data, list):
                return data
            return []
    except Exception:
        return []


def parse_user_query(user_query_str: str) -> dict:
    """解析user_query字段（可能是JSON或Python dict字符串）"""
    try:
        return json.loads(user_query_str)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(user_query_str)
        except (ValueError, SyntaxError):
            return {"role": "user", "content": str(user_query_str).strip('"').strip("'")}


def load_implicitpersona(data_dir: str, size: str = "32k") -> List[DataItem]:
    """
    加载ImplicitPersona数据集
    
    Args:
        data_dir: ImplicitPersona目录路径
        size: 数据规模 "32k" 或 "128k"
    
    Returns:
        DataItem列表
    """
    data_dir = Path(data_dir)
    benchmark_path = data_dir / "benchmark" / "text" / "benchmark.csv"
    
    items = []
    random.seed(42)  # 在循环外面设置种子，确保每行数据有不同的随机结果
    with open(benchmark_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 获取chat_history路径
            size_column = f'chat_history_{size}_link'
            chat_history_link = row.get(size_column, row.get('chat_history_32k_link', ''))
            chat_history_path = data_dir / chat_history_link
            
            # 加载chat_history
            chat_history = load_chat_history(str(chat_history_path))
            
            # 按 turn 分块（user + assistant 为一个 turn，system 单独成块）
            context_strs = group_messages_by_turn(chat_history)
            
            # 解析user_query
            user_query_dict = parse_user_query(row['user_query'])
            question = user_query_dict.get('content', str(row['user_query']))
            
            # 解析incorrect_answers
            incorrect_answers = json.loads(row['incorrect_answers'])
            
            # 构建options（correct + incorrect），参考inference.py的create_mcq_options
            options_str = None
            
            # 合并并打乱选项
            all_options = [row['correct_answer']] + incorrect_answers
            random.shuffle(all_options)
            assert len(all_options) == 4
            
            # 添加 (a), (b), (c), (d) 标签
            options = []
            for i, opt in enumerate(all_options):
                letter = chr(97 + i)  # a, b, c, d...
                options.append(f"({letter}) {opt}")
                # 记录正确答案对应的字母
                if opt == row['correct_answer']:
                    correct_answer_letter = f"({letter})"
                    
            # 转换为字符串
            options_str = "\n".join(options) if options else None
            
            item = DataItem(
                question_id=row.get('persona_id', '') + '_' + str(hash(question) % 10000),
                question=question,
                correct_answer=correct_answer_letter,
                context=context_strs,
                options=options_str,
                question_type=row.get('pref_type'),
                topic=row.get('topic_preference'),
                persona_id=row.get('persona_id'),
                extra={
                    "topic_query": row.get("topic_query"),
                    "preference": row.get("preference"),
                    "conversation_scenario": row.get("conversation_scenario"),
                    "who": row.get("who"),
                    "updated": row.get("updated"),
                    "distance_from_related_snippet_to_query": row.get(f"distance_from_related_snippet_to_query_{size}"),
                }
            )
            items.append(item)
    
    print_context_stats(items, f"ImplicitPersona-{size}")
    return items

