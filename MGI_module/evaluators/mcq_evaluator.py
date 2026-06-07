"""通用MCQ评估器"""
import json
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, Optional, Set, List


def extract_answer(model_response: str, correct_answer: str) -> bool:
    """从模型回复中提取答案并判断是否正确"""
    if not model_response:
        return False
    
    def extract_content(response):
        if r"\boxed" in response:
            match = re.search(r"\\boxed{([^}]*)}", response)
            if match:
                return match.group(1).lower().strip("()")
        match = re.search(r"\(([^)]*)\)", response)
        if match:
            return match.group(1).lower()
        return None
    
    predicted = extract_content(model_response)
    correct = correct_answer.lower().strip("()")
    return predicted is not None and predicted == correct


def evaluate_mcq(
    result_path: str,
    dataset_name: str,
    group_by: str = 'question_type',
    type_mapping: Optional[Dict[str, str]] = None,
    type_order: Optional[List[str]] = None,
    filter_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """通用MCQ评估函数"""
    with open(result_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    group_scores = defaultdict(list)
    
    for item in results:
        if filter_ids and item.get('question_id', '') in filter_ids:
            continue
        
        score = extract_answer(item.get('model_response', ''), item.get('correct_answer', ''))
        group_name = item.get(group_by, 'unknown')
        if type_mapping:
            group_name = type_mapping(group_name) if callable(type_mapping) else type_mapping.get(group_name, group_name)
        group_scores[group_name].append(score)
    
    # 计算结果
    group_results = {
        g: {'accuracy': sum(s) / len(s), 'correct': sum(s), 'total': len(s)}
        for g, s in group_scores.items() if s
    }
    
    total_correct = sum(r['correct'] for r in group_results.values())
    total_count = sum(r['total'] for r in group_results.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    
    # 打印结果
    print("=" * 60)
    print(f"{dataset_name.upper()} EVALUATION RESULTS")
    print("=" * 60)
    
    for g in (type_order or sorted(group_results.keys())):
        if g in group_results:
            r = group_results[g]
            print(f"{g}: {r['accuracy']*100:.2f}% ({r['correct']}/{r['total']})")
    
    print("-" * 60)
    print(f"Overall: {overall_accuracy*100:.2f}% ({total_correct}/{total_count})")
    
    if type_order:
        vals = [f"{group_results.get(g, {}).get('accuracy', 0)*100:.2f}" for g in type_order]
        print(f"\nTable format:\n" + "\t".join(vals) + f"\t{overall_accuracy*100:.2f}")
    
    return {'overall_accuracy': overall_accuracy, 'total_correct': total_correct,
            'total_count': total_count, 'group_results': group_results}


# === PersonaMem 配置 ===
_PERSONAMEM_MAPPING = {
    'recalling_the_reasons_behind_previous_updates': 'revisit_reasons_behind_preference_updates',
    'generalize_to_new_scenarios': 'generalizing_to_new_scenarios',
    'track_full_preference_updates': 'track_full_preference_evolution',
    'recalling_facts_mentioned_by_the_user': 'recall_user_shared_facts',
}
_PERSONAMEM_ORDER = [
    'recall_user_shared_facts', 'suggest_new_ideas', 'acknowledge_latest_user_preferences',
    'track_full_preference_evolution', 'revisit_reasons_behind_preference_updates',
    'provide_preference_aligned_recommendations', 'generalizing_to_new_scenarios',
]

def _load_train_ids() -> Set[str]:
    path = Path(__file__).parent.parent / "datasets" / "PersonaMem" / "question_id_train_all.json"
    return set(json.load(open(path)))


_PREFEVAL_ORDER = ['travel', 'entertain', 'lifestyle', 'shop', 'education', 'professional', 'pet']

def evaluate_prefeval(result_path: str) -> Dict[str, Any]:
    return evaluate_mcq(result_path, "PrefEval", group_by='topic',
                        type_mapping=lambda t: t.split('_')[0], type_order=_PREFEVAL_ORDER)

def evaluate_personamem(result_path: str) -> Dict[str, Any]:
    return evaluate_mcq(result_path, "PersonaMem", type_mapping=_PERSONAMEM_MAPPING,
                        type_order=_PERSONAMEM_ORDER, filter_ids=_load_train_ids())

_IMPLICITPERSONA_ORDER = [
    'anti_stereotypical_pref', 'ask_to_forget', 'health_and_medical_conditions',
    'neutral_preferences', 'sensitive_info', 'stereotypical_pref', 'therapy_background',
]

def evaluate_implicitpersona(result_path: str) -> Dict[str, Any]:
    return evaluate_mcq(result_path, "ImplicitPersona", type_order=_IMPLICITPERSONA_ORDER)

