import pandas as pd
import json
import re
import os
import random
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
from datetime import datetime

try:
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False
    print("[警告] tenacity 库未安装。运行: pip install tenacity")

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("[警告] openai 库未安装。运行: pip install openai")


API_KEY = "YOUR_API_KEY_HERE"
BASE_URL = "https://api.kimi.com"
MODEL_NAME = "kimi"

INPUT_FILE = "experiment_results_all_baselines.csv"
SAMPLE_SIZE = 100
RESULTS_PATH = 'kimi_evaluation_results.csv'

JUDGE_SYSTEM_PROMPT = """You are an expert poker analyst and judge. Your task is to evaluate the quality of poker decision explanations.

You will be given:
1. A poker game state
2. Two anonymous model explanations (Model A and Model B)

Note: Explanations may be in English or Chinese. Evaluate based on content quality, not language.

Rate each explanation on TWO dimensions (1-5 integer scale):

**Logic Consistency (1-5):**
- 5: Perfect logic, all claims match the game state facts, no hallucinations
- 4: Minor imprecision but generally correct
- 3: Some logical gaps or mild hallucinations
- 2: Significant errors in odds/hand evaluation
- 1: Severe hallucinations or completely wrong facts

**Strategic Depth (1-5):**
- 5: Professional-level analysis, considers multiple factors (position, odds, stack depth, opponent range)
- 4: Good analysis with most key factors mentioned
- 3: Basic reasoning, misses some important aspects
- 2: Shallow analysis, only surface-level reasoning
- 1: No meaningful strategic insight

OUTPUT FORMAT - You MUST output ONLY valid JSON:
```json
{
    "Model_A_Logic": <1-5>,
    "Model_A_Depth": <1-5>,
    "Model_B_Logic": <1-5>,
    "Model_B_Depth": <1-5>
}
```

Output ONLY the JSON, nothing else."""


def build_judge_prompt(row: pd.Series, hype_first: bool) -> Tuple[str, str, str, bool]:
    game_state = f"""**Game State:**
- Hole Cards: {row.get('holding', 'N/A')}
- Board: {row.get('board_flop', '')} {row.get('board_turn', '')} {row.get('board_turn.1', '')}
- Pot Size: ${row.get('pot_size', 0)}
- Position: {row.get('hero_position', 'N/A')}
- Street: {row.get('evaluation_at', 'N/A')}
- Available Actions: {row.get('available_moves', 'N/A')}
- Optimal Action: {row.get('optimal_action', 'N/A')}"""
    
    hype_exp = str(row.get('hype_explanation', 'No explanation'))[:800]
    kimi_exp = str(row.get('kimi_explanation', 'No explanation'))[:800]
    
    if hype_first:
        model_a_exp = hype_exp
        model_b_exp = kimi_exp
        a_name = "HypeTree"
        b_name = "Kimi"
    else:
        model_a_exp = kimi_exp
        model_b_exp = hype_exp
        a_name = "Kimi"
        b_name = "HypeTree"
    
    prompt = f"""{game_state}

**Model A Explanation:**
{model_a_exp}

**Model B Explanation:**
{model_b_exp}

Evaluate both explanations and output your scores as JSON."""
    
    return prompt, a_name, b_name, hype_first


def parse_judge_response(response: str) -> Optional[Dict]:
    if not response:
        return None
    
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response, re.IGNORECASE)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    json_patterns = [
        r'\{[^{}]*"Model_A_Logic"[^{}]*\}',
        r'\{[\s\S]*?\}'
    ]
    for pattern in json_patterns:
        match = re.search(pattern, response)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    
    scores = {}
    patterns = [
        (r'Model_A_Logic["\s:]+(\d)', 'Model_A_Logic'),
        (r'Model_A_Depth["\s:]+(\d)', 'Model_A_Depth'),
        (r'Model_B_Logic["\s:]+(\d)', 'Model_B_Logic'),
        (r'Model_B_Depth["\s:]+(\d)', 'Model_B_Depth'),
    ]
    for pattern, key in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            scores[key] = int(match.group(1))
    
    if len(scores) == 4:
        return scores
    
    return None


def call_judge_api(prompt: str, api_key: str) -> str:
    if not HAS_OPENAI:
        raise ImportError("openai 库未安装")
    
    client = openai.OpenAI(api_key=api_key, base_url=BASE_URL)
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=200
    )
    
    return response.choices[0].message.content


if HAS_TENACITY:
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)),
        reraise=True
    )
    def call_judge_api_with_retry(prompt: str, api_key: str) -> str:
        return call_judge_api(prompt, api_key)
else:
    def call_judge_api_with_retry(prompt: str, api_key: str) -> str:
        return call_judge_api(prompt, api_key)


def evaluate_single_row(row: pd.Series, api_key: str) -> Dict:
    hype_first = random.random() < 0.5
    prompt, a_name, b_name, hype_first = build_judge_prompt(row, hype_first)
    
    try:
        response = call_judge_api_with_retry(prompt, api_key)
        scores = parse_judge_response(response)
        
        if scores:
            if hype_first:
                return {
                    'hype_logic': scores.get('Model_A_Logic', 0),
                    'hype_depth': scores.get('Model_A_Depth', 0),
                    'kimi_logic': scores.get('Model_B_Logic', 0),
                    'kimi_depth': scores.get('Model_B_Depth', 0),
                    'success': True,
                    'raw_response': response[:200]
                }
            else:
                return {
                    'hype_logic': scores.get('Model_B_Logic', 0),
                    'hype_depth': scores.get('Model_B_Depth', 0),
                    'kimi_logic': scores.get('Model_A_Logic', 0),
                    'kimi_depth': scores.get('Model_A_Depth', 0),
                    'success': True,
                    'raw_response': response[:200]
                }
        else:
            return {
                'hype_logic': 0,
                'hype_depth': 0,
                'kimi_logic': 0,
                'kimi_depth': 0,
                'success': False,
                'raw_response': response[:200] if response else 'No response'
            }
    
    except Exception as e:
        return {
            'hype_logic': 0,
            'hype_depth': 0,
            'kimi_logic': 0,
            'kimi_depth': 0,
            'success': False,
            'raw_response': f'Error: {str(e)}'
        }


def calculate_statistics(results: List[Dict]) -> Dict:
    valid_results = [r for r in results if r.get('success') and r.get('hype_logic', 0) > 0]
    
    if not valid_results:
        return {
            'hype_logic_avg': 0, 'hype_depth_avg': 0,
            'kimi_logic_avg': 0, 'kimi_depth_avg': 0,
            'valid_count': 0
        }
    
    hype_logic_sum = sum(r['hype_logic'] for r in valid_results)
    hype_depth_sum = sum(r['hype_depth'] for r in valid_results)
    kimi_logic_sum = sum(r['kimi_logic'] for r in valid_results)
    kimi_depth_sum = sum(r['kimi_depth'] for r in valid_results)
    n = len(valid_results)
    
    return {
        'hype_logic_avg': hype_logic_sum / n,
        'hype_depth_avg': hype_depth_sum / n,
        'kimi_logic_avg': kimi_logic_sum / n,
        'kimi_depth_avg': kimi_depth_sum / n,
        'valid_count': n
    }


def print_results_table(stats: Dict):
    print("\n" + "=" * 80)
    print("                    TABLE: Kimi Explanation Quality Evaluation")
    print("=" * 80)
    
    print("\n## Explanation Quality Scores (1-5 Scale)\n")
    print("| Metric | HypeTree (Ours) | Kimi | Difference |")
    print("|--------|-----------------|------|------------|")
    
    logic_diff = stats['hype_logic_avg'] - stats['kimi_logic_avg']
    depth_diff = stats['hype_depth_avg'] - stats['kimi_depth_avg']
    
    print(f"| **Logic Consistency** | {stats['hype_logic_avg']:.2f} | {stats['kimi_logic_avg']:.2f} | {logic_diff:+.2f} |")
    print(f"| **Strategic Depth** | {stats['hype_depth_avg']:.2f} | {stats['kimi_depth_avg']:.2f} | {depth_diff:+.2f} |")
    
    print(f"\n**Valid Evaluations: {stats['valid_count']}**")
    
    print("\n" + "=" * 80)
    print("                         LaTeX Table Format")
    print("=" * 80)
    
    print("""
\\begin{table}[h]
\\centering
\\caption{Kimi Explanation Quality Evaluation (1-5 Scale)}
\\label{tab:kimi_explanation_quality}
\\begin{tabular}{lccc}
\\toprule
\\textbf{Metric} & \\textbf{HypeTree} & \\textbf{Kimi} & \\textbf{Diff} \\\\
\\midrule""")
    
    print(f"Logic Consistency & \\textbf{{{stats['hype_logic_avg']:.2f}}} & {stats['kimi_logic_avg']:.2f} & {logic_diff:+.2f} \\\\")
    print(f"Strategic Depth & \\textbf{{{stats['hype_depth_avg']:.2f}}} & {stats['kimi_depth_avg']:.2f} & {depth_diff:+.2f} \\\\")
    
    print("""\\bottomrule
\\end{tabular}
\\end{table}""")
    
    print("\n" + "=" * 80)


def main():
    print("=" * 80)
    print("           Kimi Explanation Quality Evaluation")
    print("=" * 80)
    
    if not HAS_OPENAI:
        print("[错误] 需要安装 openai 库")
        return
    
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"\n[成功] 加载 {len(df)} 条实验结果")
    except FileNotFoundError:
        print(f"\n[错误] 找不到文件: {INPUT_FILE}")
        return
    
    if 'kimi_explanation' not in df.columns:
        print("[错误] 数据中没有 kimi_explanation 列")
        return
    
    valid_df = df[(df['kimi_action'].notna()) & 
                  (df['kimi_action'] != 'Error') & 
                  (df['kimi_explanation'].notna())].copy()
    print(f"[信息] 有效 Kimi 数据: {len(valid_df)} 条")
    
    if len(valid_df) < SAMPLE_SIZE:
        sample_size = len(valid_df)
        print(f"[警告] 有效数据不足 {SAMPLE_SIZE} 条，使用全部 {sample_size} 条")
    else:
        sample_size = SAMPLE_SIZE
    
    sample_df = valid_df.sample(n=sample_size, random_state=42)
    print(f"[信息] 随机抽样 {sample_size} 条进行评测")
    
    print(f"\n[开始] LLM-as-a-Judge 评测...")
    print("-" * 80)
    
    results = []
    errors = []
    
    for idx, row in tqdm(sample_df.iterrows(), total=sample_size, desc="Evaluating"):
        eval_result = evaluate_single_row(row, API_KEY)
        
        result = {
            'row_id': idx,
            'holding': row.get('holding', ''),
            'optimal_action': row.get('optimal_action', ''),
            'hype_action': row.get('hype_action', ''),
            'kimi_action': row.get('kimi_action', ''),
            **eval_result
        }
        results.append(result)
        
        if not eval_result['success']:
            errors.append((idx, eval_result.get('raw_response', 'Unknown error')))
    
    print("-" * 80)
    
    stats = calculate_statistics(results)
    
    print_results_table(stats)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False, encoding='utf-8-sig')
    print(f"\n[完成] 详细结果已保存到: {RESULTS_PATH}")
    
    if errors:
        print(f"\n[警告] {len(errors)} 条评测失败")
        for idx, err in errors[:3]:
            print(f"  Row {idx}: {err[:50]}...")


if __name__ == '__main__':
    main()
