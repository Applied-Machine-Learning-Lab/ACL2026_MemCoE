"""PrefEval数据集加载器"""
import json
from pathlib import Path
from typing import List
from .base import DataItem, group_messages_by_turn, print_context_stats


def load_inter_turns(data_dir: Path, count: int) -> List[dict]:
    """加载inter_turns对话"""
    if count <= 0:
        return []
    path = data_dir / "filtered_inter_turns.json"
    with open(path, "r") as f:
        all_turns = json.load(f)
    
    messages = []
    for turn_data in all_turns:
        for msg in turn_data["conversation"]:
            messages.append({"role": msg["role"], "content": msg["content"]})
            if len(messages) >= count * 2:  # 每轮包含 user + assistant
                return messages
    return messages


def load_prefeval(
    data_dir: str, 
    pref_form: str = "explicit",
    inter_turns: int = 0
) -> List[DataItem]:
    """
    加载PrefEval数据集
    
    Args:
        data_dir: PrefEval目录路径
        pref_form: "explicit" 或 "implicit"
        inter_turns: 插入的无关对话轮数
    
    Returns:
        DataItem列表
    """
    data_dir = Path(data_dir)
    
    # 加载explicit preferences（始终需要）
    with open(data_dir / "explicit_preferences_shuffled.json", "r") as f:
        explicit_data = json.load(f)
    
    # 加载implicit preferences（如需要）
    implicit_data = None
    if pref_form == "implicit":
        with open(data_dir / "implicit_preferences_shuffled.json", "r") as f:
            implicit_data = json.load(f)
    
    # 加载inter_turns
    inter_turns_msgs = load_inter_turns(data_dir, inter_turns)
    
    items = []
    
    for topic, topic_items in explicit_data.items():
        topic_implicit = implicit_data[topic] if implicit_data else None
        
        for idx, item in enumerate(topic_items):
            preference = item["preference"]
            question = item["question"]
            
            # 构建context（对话历史）
            context_msgs = []
            
            if pref_form == "explicit":
                # 显式偏好：直接陈述偏好
                options = item.get("classification_task_options", [])
                options_str = "\n".join(options) if options else None
                correct_answer = item.get("correct_answer")
                context_msgs.append({"role": "user", "content": preference})
                # context_msgs.append({"role": "assistant", "content": "I understand your preference. I'll keep this in mind when making recommendations for you."})
            else:
                # 隐式偏好：通过对话暗示偏好
                implicit_item = topic_implicit[idx]
                options = implicit_item.get("options", [])
                options_str = "\n".join(options) if options else None
                correct_answer = implicit_item.get("correct_answer")
                conversation = implicit_item["conversation"]
                context_msgs.append({"role": "user", "content": conversation["query"]})
                context_msgs.append({"role": "assistant", "content": conversation["assistant_options"]})
                context_msgs.append({"role": "user", "content": conversation["user_selection"]})
                context_msgs.append({"role": "assistant", "content": conversation["assistant_acknowledgment"]})
            
            # 添加inter_turns
            context_msgs.extend(inter_turns_msgs)
            
            # 按 turn 分块（user + assistant 为一个 turn）
            context_strs = group_messages_by_turn(context_msgs)
            
            item_data = DataItem(
                question_id=f"{topic}_{idx}",
                question=question,
                correct_answer=correct_answer,
                context=context_strs,
                options=options_str,
                question_type=pref_form,
                topic=topic,
                persona_id=None,
                extra={
                    "preference": preference,
                    "explanation": item.get("explanation"),
                    "inter_turns": inter_turns,
                }
            )
            items.append(item_data)
    
    print_context_stats(items, f"PrefEval-{pref_form}")
    return items

