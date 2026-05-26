import json
import argparse
import re
from tqdm import tqdm
from transformers import AutoTokenizer

ASSISTANT_PROMPT = "You are a logical task solver. Read the context, question and options carefully. Then, provide a step-by-step reasoning chain to solve the problem. Finally, output the answer."

def parse_args():
    parser = argparse.ArgumentParser(description="Generate Symmetric Fact Repetition Prompts")
    # 只需要 Tokenizer 路径即可
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model tokenizer")
    parser.add_argument("--target_test_path", type=str, required=True, help="Path to the test dataset JSON")
    parser.add_argument("--output_json", type=str, default="symmetric_rep_prompts.json", help="Path to save the generated prompts")
    return parser.parse_args()

def extract_facts(context_text):
    """
    将 Context 切分为独立的事实 (Facts)。
    支持按句号加空格或换行符切分，非常适合逻辑推理数据集。
    """
    if not context_text:
        return []
    # 使用正则匹配：匹配句号后面的空白符，或者直接匹配换行符
    raw_facts = re.split(r'(?<=\.)\s+|\n+', context_text.strip())
    # 清理两端空白并过滤掉空字符串
    facts = [f.strip() for f in raw_facts if f.strip()]
    return facts

def format_symmetric_repetition(item):
    """
    逆序与对称重复的格式化函数。
    结构: <Forward Facts> <Question> <Options> <过渡句> <Backward Facts> <Question> <Options> Reasoning:
    """
    text = ""
    context = item.get('context', '').strip()
    question = item.get('question', '').strip()
    opts = item.get('options', [])
    
    # 获取切分后的 facts 并构建正序与逆序文本
    facts = extract_facts(context)
    forward_context = " ".join(facts)
    backward_context = " ".join(reversed(facts))
    
    # 提前处理 Options 字符串，方便后续两次调用
    opts_str = ""
    if opts:
        opts_str = ' '.join(opts) if isinstance(opts, list) else str(opts)
    
    # 1. 首次输入正序 Context
    if forward_context:
        text += f"Context: {forward_context}\n"
        
    # 2. 首次输入 Question
    if question:
        text += f"Question: {question}\n"
        
    # 3. 首次输入 Options
    if opts_str:
        text += f"Options: {opts_str}\n"
        
    # 4. 对称逆序重复 (过渡句 + Backward Facts)
    if backward_context:
        text += f"\nLet me review the facts in reverse order to build the logical graph:\n"
        text += f"Context: {backward_context}\n"
        
    # 5. 再次输入 Question 和 Options
    if question:
        text += f"\nQuestion: {question}\n"
        
    if opts_str:
        text += f"Options: {opts_str}\n"
        
    # 6. 引导输出 (确保与下游的 Regex 解析逻辑完美兼容)
    text += "Reasoning:"
    
    return text

def apply_chat_template(tokenizer, content):
    messages = [
        {"role": "system", "content": ASSISTANT_PROMPT}, 
        {"role": "user", "content": content}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    args = parse_args()
    
    print(f"Loading test data from: {args.target_test_path}")
    with open(args.target_test_path, 'r', encoding='utf-8') as f:
        target_test = json.load(f)

    # 仅加载 Tokenizer，无需加载模型参数，速度极快
    print(f"Loading Tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    final_output = []
    
    for t_idx, target_item in enumerate(tqdm(target_test, desc="Formatting Symmetric Repetition")):
        # 1. 构建 Symmetric Repetition 的纯文本内容
        full_content = format_symmetric_repetition(target_item)
        
        # 2. 注入模型的特殊指令微调格式 (Chat Template)
        final_prompt = apply_chat_template(tokenizer, full_content)
        
        final_output.append({
            "target_id": t_idx,
            "best_prompt": final_prompt,
            "ground_truth": str(target_item.get('answer', ''))
        })

    # 3. 结果保存
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False)
        
    print(f"Symmetric Repetition prompts successfully saved to: {args.output_json}")

if __name__ == "__main__":
    main()