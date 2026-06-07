"""PersonaBench数据集加载器"""
import json
from pathlib import Path
from typing import List
from .base import DataItem, print_context_stats


def load_json(file_path: str):
    with open(file_path, 'r') as f:
        return json.load(f)


def convert_json_to_plain_text(json_data, exclude=None):
    """Convert json data to plain text, excluding specified keys"""
    if exclude is None:
        exclude = []
    
    def remove_key(data, key_to_remove):
        if isinstance(data, dict):
            return {k: remove_key(v, key_to_remove) for k, v in data.items() if k != key_to_remove}
        elif isinstance(data, list):
            return [remove_key(item, key_to_remove) for item in data]
        return data
    
    for key in exclude:
        json_data = remove_key(json_data, key)
    return json.dumps(json_data, separators=(',', ':'), ensure_ascii=False)


def load_personabench(
    data_dir: str, 
    community_ids: List[str] = None, 
    noise: str = "0.0",
    num_people: int = 3
) -> List[DataItem]:
    """
    加载PersonaBench数据集
    
    Args:
        data_dir: PersonaBench/eval_data/eval_data_v1 目录路径
        community_ids: 社区ID列表，如 ["community_0", "community_1"]
        noise: 噪声等级 "0.0", "0.3", "0.5", "0.7"
        num_people: 每个社区评估的人数（数据集只有前3人有完整数据）
    
    Returns:
        DataItem列表
    """
    data_dir = Path(data_dir)
    if community_ids is None:
        community_ids = ["community_0", "community_1"]
    
    items = []
    
    for community_id in community_ids:
        community_path = data_dir / "synthetic_data" / community_id
        
        # 加载eval info
        eval_info_all = load_json(community_path / 'eval_info' / 'eval_info_all.json')
        
        # 加载context数据
        noise_dir = community_path / 'private_data' / f"noise_{noise}"
        conversation_data = load_json(noise_dir / "conversation_data_all.json")
        user_ai_interaction_data = load_json(noise_dir / "user_ai_interaction_data_all.json")
        purchase_history_data = load_json(noise_dir / "purchase_history_data_all.json")
        
        # 构建name -> data查找表
        conv_lookup = {entry["Name"]: entry["Data"] for entry in conversation_data}
        ai_lookup = {entry["Name"]: entry["Data"] for entry in user_ai_interaction_data}
        purchase_lookup = {entry["Name"]: entry["Data"] for entry in purchase_history_data}
        
        # 处理每个人（只处理前num_people个，因为数据集只有这些人有完整数据）
        for eval_info_dict in eval_info_all[:num_people]:
            name = eval_info_dict["Name"]
            qa_list = eval_info_dict["Eval_Info"]["qa"]
            
            # 构建context - 按session分块，每个session作为一个chunk
            context_parts = []
            
            # conversation_data: 遍历每个对话目标 -> Conversations中的每个session
            if name in conv_lookup:
                for sub_conversation_data in conv_lookup[name]:
                    for data_entry in sub_conversation_data["Conversations"]:
                        chunk = convert_json_to_plain_text(data_entry, exclude=["segment_id", "session"])
                        context_parts.append(chunk)
            
            # user_ai_interaction_data: 遍历Data中的每个session
            if name in ai_lookup:
                for data_entry in ai_lookup[name]:
                    chunk = convert_json_to_plain_text(data_entry, exclude=["segment_id", "session"])
                    context_parts.append(chunk)
            
            # purchase_history_data: 遍历Data中的每个session
            if name in purchase_lookup:
                for data_entry in purchase_lookup[name]:
                    chunk = convert_json_to_plain_text(data_entry, exclude=["segment_id", "session"])
                    context_parts.append(chunk)
            
            # 对每个问题创建DataItem
            for qa in qa_list:
                item = DataItem(
                    question_id=qa["q_id"],
                    question=qa["question"],
                    correct_answer=str(qa["answer"]),
                    context=context_parts,  # PersonaBench context作为列表
                    options=None,  # PersonaBench是开放式问答
                    question_type=qa.get("type"),
                    topic=None,
                    persona_id=name,
                    extra={
                        "community": community_id,
                        "difficulty": qa.get("difficulty"),
                        "outdated_value": qa.get("outdated_value"),
                        "noise": noise,
                    }
                )
                items.append(item)
    
    print_context_stats(items, f"PersonaBench-noise_{noise}")
    return items

