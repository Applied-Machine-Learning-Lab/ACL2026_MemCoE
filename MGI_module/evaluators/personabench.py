"""PersonaBench评估器 - Precision/Recall/F1"""
import json
import re
from collections import defaultdict
from typing import Dict, Any, Set, List, Tuple


def clean_text(text: str) -> str:
    """移除非字母数字字符并转为小写"""
    text = re.sub(r'[^a-zA-Z0-9\s]', '', str(text))
    return text.strip().lower()


def split_into_words(text: str) -> Set[str]:
    """将文本分割为单词集合"""
    return set(clean_text(text).split())


def calculate_precision_recall_f1(gt_set: Set[str], pred_set: Set[str]) -> Tuple[float, float, float]:
    """计算Precision, Recall, F1"""
    true_positives = len(gt_set & pred_set)
    false_positives = len(pred_set - gt_set)
    false_negatives = len(gt_set - pred_set)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


def evaluate_personabench(result_path: str) -> Dict[str, Any]:
    """
    评估PersonaBench结果
    
    Args:
        result_path: 结果JSON文件路径
    
    Returns:
        评估结果字典
    """
    # 加载结果
    with open(result_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 统计
    category_scores = defaultdict(lambda: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "count": 0})
    detailed_results = []
    
    for item in results:
        answer = item.get('correct_answer', '')
        prediction = item.get('model_response', '')
        question_type = item.get('question_type', 'unknown')
        difficulty = item.get('difficulty', 'easy')
        
        # 跳过主观题
        if question_type == 'Subjective':
            continue
        
        # 转换answer为单词集合
        if isinstance(answer, str):
            gt_set = split_into_words(answer)
        elif isinstance(answer, list):
            gt_words = [split_into_words(str(word)) for word in answer]
            gt_set = set().union(*gt_words) if gt_words else set()
        elif isinstance(answer, (int, float)):
            gt_set = split_into_words(str(answer))
        else:
            gt_set = set()
        
        # 转换prediction为单词集合
        pred_set = split_into_words(str(prediction)) if prediction else set()
        
        # 计算指标
        precision, recall, f1 = calculate_precision_recall_f1(gt_set, pred_set)
        
        # 类别key
        if question_type == "Preference":
            q_category = f"Preference_{difficulty}"
        else:
            q_category = question_type.replace(' ', '_')
        
        # 存储详细结果
        detailed_results.append({
            "question_id": item.get('question_id'),
            "question": item.get('user_question_or_message'),
            "answer": answer,
            "prediction": prediction,
            "type": question_type,
            "difficulty": difficulty,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        })
        
        # 累计分数
        category_scores[q_category]["precision"] += precision
        category_scores[q_category]["recall"] += recall
        category_scores[q_category]["f1"] += f1
        category_scores[q_category]["count"] += 1
        
        category_scores["Overall"]["precision"] += precision
        category_scores["Overall"]["recall"] += recall
        category_scores["Overall"]["f1"] += f1
        category_scores["Overall"]["count"] += 1
    
    # 计算平均值
    for category, s in category_scores.items():
        if s["count"] > 0:
            s["avg_precision"] = round(s["precision"] / s["count"], 4)
            s["avg_recall"] = round(s["recall"] / s["count"], 4)
            s["avg_f1"] = round(s["f1"] / s["count"], 4)
        del s["precision"]
        del s["recall"]
        del s["f1"]
    
    # 打印结果 - 表格格式
    category_order = ["Basic_information", "Preference_easy", "Preference_hard", "Social", "Overall"]
    
    # 第一行：类别表头
    print("\t\t".join(category_order))
    
    # 第二行：指标表头
    print("\t".join(["Recall\tF1"] * len(category_order)))
    
    # 第三行：数据
    data_values = [f"{category_scores[key]['avg_recall'] * 100:.2f}\t{category_scores[key]['avg_f1'] * 100:.2f}" for key in category_order]
    print("\t".join(data_values))
    
    return {
        'category_scores': dict(category_scores),
        'detailed_results': detailed_results
    }

