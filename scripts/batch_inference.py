import pandas as pd
import asyncio
import argparse
import os
import re
import json
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Any

from poker_game import Card, Rank, Suit, GameState, GameAction
from HypeTree import HypeTree, HypeTreePlayer

try:
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False
    print("[警告] tenacity 库未安装，将不使用重试机制。运行: pip install tenacity")

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("[警告] openai 库未安装，LLM 功能将不可用。运行: pip install openai")


API_KEY = "YOUR_API_KEY_HERE"  # 请在此处填入您的 DeepSeek API Key
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-chat"  # 切换为 deepseek-chat 加速推理

CHECKPOINT_INTERVAL = 10
TEMP_CSV_PATH = 'experiment_results_checkpoint.csv'
FINAL_CSV_PATH = 'experiment_final_results.csv'


SUIT_MAP = {
    's': Suit.SPADES, 'h': Suit.HEARTS, 'd': Suit.DIAMONDS, 'c': Suit.CLUBS,
    'S': Suit.SPADES, 'H': Suit.HEARTS, 'D': Suit.DIAMONDS, 'C': Suit.CLUBS
}

RANK_MAP = {
    '2': Rank.TWO, '3': Rank.THREE, '4': Rank.FOUR, '5': Rank.FIVE,
    '6': Rank.SIX, '7': Rank.SEVEN, '8': Rank.EIGHT, '9': Rank.NINE,
    'T': Rank.TEN, 'J': Rank.JACK, 'Q': Rank.QUEEN, 'K': Rank.KING, 'A': Rank.ACE,
    't': Rank.TEN, 'j': Rank.JACK, 'q': Rank.QUEEN, 'k': Rank.KING, 'a': Rank.ACE
}

SYSTEM_PROMPT = """You are a professional poker AI system. Analyze the given poker state and make the optimal decision.

CRITICAL: You MUST output ONLY a valid JSON object. No other text before or after.

Required JSON format:
```json
{
    "action": "Fold" | "Check" | "Call" | "Raise",
    "explanation": "Brief explanation of your reasoning"
}
```

Actions:
- Fold: Give up the hand
- Check: Pass without betting (only when no bet to call)
- Call: Match the current bet
- Raise: Increase the bet

Output ONLY the JSON, nothing else."""


def parse_card_string(card_str: str) -> List[Card]:
    if not card_str or pd.isna(card_str):
        return []
    
    cards = []
    pattern = r'([2-9TJQKAtjqka])([shdcSHDC])'
    matches = re.findall(pattern, str(card_str))
    
    for rank_char, suit_char in matches:
        rank = RANK_MAP.get(rank_char)
        suit = SUIT_MAP.get(suit_char)
        if rank and suit:
            cards.append(Card(rank, suit))
    
    return cards


def parse_available_moves(moves_str: str) -> List[Tuple[str, int]]:
    if not moves_str or pd.isna(moves_str):
        return []
    
    moves = []
    moves_str = str(moves_str).strip('[]').replace("'", '').replace('"', '')
    
    for part in moves_str.split(','):
        part = part.strip()
        if not part:
            continue
        
        if part.lower() == 'fold':
            moves.append(('fold', 0))
        elif part.lower() == 'check':
            moves.append(('check', 0))
        elif part.lower() == 'call':
            moves.append(('call', 0))
        elif 'raise' in part.lower():
            match = re.search(r'raise\s*(\d+)', part, re.IGNORECASE)
            amount = int(match.group(1)) if match else 0
            moves.append(('raise', amount))
        elif 'bet' in part.lower():
            match = re.search(r'bet\s*(\d+)', part, re.IGNORECASE)
            amount = int(match.group(1)) if match else 0
            moves.append(('bet', amount))
    
    return moves


def normalize_action(action: str, amount: int = 0) -> str:
    action_lower = str(action).lower().strip()
    
    if action_lower in ['fold', 'f']:
        return 'Fold'
    elif action_lower in ['check', 'ch', 'x']:
        return 'Check'
    elif action_lower in ['call', 'c']:
        return 'Call'
    elif 'raise' in action_lower or 'bet' in action_lower or action_lower in ['r', 'b']:
        return 'Raise'
    
    return action_lower.capitalize()


def row_to_game_state(row: pd.Series) -> Tuple[GameState, List[Card]]:
    hole_cards = parse_card_string(row.get('holding', ''))
    
    community_cards = []
    for col in ['board_flop', 'board_turn', 'board_turn.1']:
        val = row.get(col, '')
        if pd.notna(val) and str(val).strip():
            community_cards.extend(parse_card_string(str(val)))
    
    evaluation_at = str(row.get('evaluation_at', 'flop')).lower()
    betting_round = evaluation_at if evaluation_at in ['preflop', 'flop', 'turn', 'river'] else 'flop'
    
    pot_size = int(row.get('pot_size', 15))
    
    hero_position = str(row.get('hero_position', 'IP')).upper()
    aggressor_position = str(row.get('aggressor_position', '')).upper()
    
    available_moves = parse_available_moves(row.get('available_moves', ''))
    
    has_check = any(move == 'check' for move, _ in available_moves)
    
    current_bet = 0
    to_call = 0
    
    if has_check:
        current_bet = 0
    else:
        for move, amount in available_moves:
            if move == 'call':
                to_call = amount if amount > 0 else 10
                current_bet = to_call
            elif move in ['raise', 'bet']:
                current_bet = amount
    
    player_chips = {
        'Hero': 1000,
        'Villain': 1000
    }
    
    player_hole_cards = {
        'Hero': hole_cards,
        'Villain': []
    }
    
    game_state = GameState(
        betting_round=betting_round,
        pot_size=pot_size,
        current_bet=current_bet,
        player_chips=player_chips,
        player_hole_cards=player_hole_cards,
        active_players=['Hero', 'Villain'],
        to_act='Hero',
        community_cards=community_cards
    )
    
    return game_state, hole_cards


def get_hypetree_decision(hypetree: HypeTree, row: pd.Series) -> Dict[str, Any]:
    try:
        game_state, hole_cards = row_to_game_state(row)
        
        if not hole_cards:
            return {
                'hype_action': 'Error',
                'hype_amount': 0,
                'hype_explanation': 'Failed to parse hole cards',
                'hype_success': False,
                'gnn_bluff_prob': None
            }
        
        action, amount, report = hypetree.get_decision(game_state, hole_cards, 'Hero')
        
        bluff_prob = None
        prob_match = re.search(r'诈唬概率\s+(\d+\.?\d*)%', report)
        if prob_match:
            bluff_prob = float(prob_match.group(1)) / 100.0
        
        return {
            'hype_action': normalize_action(action.value, amount),
            'hype_amount': amount,
            'hype_explanation': report,
            'hype_success': True,
            'gnn_bluff_prob': bluff_prob
        }
    
    except Exception as e:
        return {
            'hype_action': 'Error',
            'hype_amount': 0,
            'hype_explanation': f'HypeTree error: {str(e)}',
            'hype_success': False,
            'gnn_bluff_prob': None
        }


def parse_llm_response(response_content: str) -> Tuple[str, str, int]:
    
    if not response_content:
        return 'Fold', 'No response', 0
    
    action = 'Fold'
    explanation = response_content[:300] if len(response_content) > 300 else response_content
    amount = 0
    
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response_content, re.IGNORECASE)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            if data.get('action'):
                action = data.get('action')
            if data.get('explanation'):
                explanation = data.get('explanation')
            return normalize_action(action), explanation, amount
        except json.JSONDecodeError:
            pass
    
    json_patterns = [
        r'\{"action"\s*:\s*"[^"]*"[^}]*\}',
        r'\{[^{}]*"action"[^{}]*\}'
    ]
    for pattern in json_patterns:
        json_match = re.search(pattern, response_content)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                if data.get('action'):
                    action = data.get('action')
                if data.get('explanation'):
                    explanation = data.get('explanation')
                return normalize_action(action), explanation, amount
            except json.JSONDecodeError:
                continue
    
    action_keywords = [
        (r'\bFold\b', 'Fold'),
        (r'\bCheck\b', 'Check'),
        (r'\bCall\b', 'Call'),
        (r'\bRaise\b', 'Raise'),
        (r'\bBet\b', 'Raise'),
    ]
    
    for pattern, act in action_keywords:
        if re.search(pattern, response_content, re.IGNORECASE):
            action = act
            break
    
    return normalize_action(action), explanation, amount


def call_deepseek_api(prompt: str, api_key: str) -> str:
    
    if not HAS_OPENAI:
        raise ImportError("openai 库未安装")
    
    client = openai.OpenAI(
        api_key=api_key,
        base_url=BASE_URL
    )
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=2000
    )
    
    return response.choices[0].message.content


if HAS_TENACITY:
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)),
        reraise=True
    )
    def call_deepseek_api_with_retry(prompt: str, api_key: str) -> str:
        return call_deepseek_api(prompt, api_key)
else:
    def call_deepseek_api_with_retry(prompt: str, api_key: str) -> str:
        return call_deepseek_api(prompt, api_key)


def get_llm_cot_baseline(row: pd.Series, api_key: str = None) -> Dict[str, Any]:
    
    holding = row.get('holding', '')
    board_flop = row.get('board_flop', '')
    board_turn = row.get('board_turn', '')
    board_turn_1 = row.get('board_turn.1', '')
    pot_size = row.get('pot_size', 0)
    hero_position = row.get('hero_position', 'IP')
    aggressor_position = row.get('aggressor_position', '')
    evaluation_at = row.get('evaluation_at', 'flop')
    available_moves = row.get('available_moves', '')
    
    board_str = board_flop
    if pd.notna(board_turn) and str(board_turn).strip():
        board_str += f" {board_turn}"
    if pd.notna(board_turn_1) and str(board_turn_1).strip():
        board_str += f" {board_turn_1}"
    
    prompt = f"""Analyze this poker hand and decide the optimal action.

**State:**
- Hole Cards: {holding}
- Board: {board_str if board_str else 'None'}
- Pot: ${pot_size}
- Position: {hero_position}
- Street: {evaluation_at}
- Available: {available_moves}

Output JSON only."""

    if not api_key:
        return {
            'llm_action': 'Skipped',
            'llm_explanation': 'API key not provided. Set API_KEY variable.',
            'llm_success': False,
            'llm_model': MODEL_NAME
        }
    
    if not HAS_OPENAI:
        return {
            'llm_action': 'Error',
            'llm_explanation': 'openai package not installed. Run: pip install openai',
            'llm_success': False,
            'llm_model': 'N/A'
        }
    
    try:
        response_content = call_deepseek_api_with_retry(prompt, api_key)
        
        action, explanation, amount = parse_llm_response(response_content)
        
        return {
            'llm_action': action,
            'llm_amount': amount,
            'llm_explanation': explanation,
            'llm_full_response': response_content,
            'llm_success': True,
            'llm_model': MODEL_NAME
        }
    
    except openai.RateLimitError as e:
        return {
            'llm_action': 'RateLimit',
            'llm_explanation': f'Rate limit exceeded: {str(e)}',
            'llm_success': False,
            'llm_model': MODEL_NAME
        }
    except openai.APITimeoutError as e:
        return {
            'llm_action': 'Timeout',
            'llm_explanation': f'API timeout: {str(e)}',
            'llm_success': False,
            'llm_model': MODEL_NAME
        }
    except Exception as e:
        return {
            'llm_action': 'Error',
            'llm_explanation': f'API error: {str(e)}',
            'llm_success': False,
            'llm_model': MODEL_NAME
        }


def calculate_accuracy(results_df: pd.DataFrame) -> Dict[str, float]:
    valid_results = results_df[results_df['hype_success'] == True].copy()
    
    if len(valid_results) == 0:
        return {'hype_accuracy': 0.0, 'llm_accuracy': 0.0, 'total': 0}
    
    valid_results['hype_normalized'] = valid_results['hype_action'].apply(normalize_action)
    valid_results['gt_normalized'] = valid_results['optimal_action'].apply(normalize_action)
    
    hype_correct = (valid_results['hype_normalized'] == valid_results['gt_normalized']).sum()
    hype_accuracy = hype_correct / len(valid_results)
    
    llm_accuracy = 0.0
    llm_total = 0
    if 'llm_success' in valid_results.columns:
        llm_valid = valid_results[valid_results['llm_success'] == True]
        llm_total = len(llm_valid)
        if llm_total > 0:
            llm_valid = llm_valid.copy()
            llm_valid['llm_normalized'] = llm_valid['llm_action'].apply(normalize_action)
            llm_correct = (llm_valid['llm_normalized'] == llm_valid['gt_normalized']).sum()
            llm_accuracy = llm_correct / llm_total
    
    return {
        'hype_accuracy': hype_accuracy,
        'llm_accuracy': llm_accuracy,
        'total': len(valid_results),
        'llm_total': llm_total
    }


def save_checkpoint(results: List[Dict], path: str):
    if not results:
        return
    
    df = pd.DataFrame(results)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"\n[Checkpoint] 已保存 {len(results)} 条结果到 {path}")


def load_checkpoint(path: str) -> Tuple[List[Dict], int]:
  
    if not os.path.exists(path):
        return [], 0
    
    try:
        df = pd.read_csv(path)
        results = df.to_dict('records')
        processed_count = len(results)
        print(f"[断点续传] 发现已有 {processed_count} 条结果，将从断点继续")
        return results, processed_count
    except Exception as e:
        print(f"[警告] 读取断点文件失败: {e}，将从头开始")
        return [], 0


def run_batch_inference(
    test_data_path: str = 'test_data.csv',
    debug_limit: int = None,
    skip_llm: bool = False,
    api_key: str = None
):
    print("=" * 78)
    print("HypeTree Neuro-Symbolic 系统批量测试")
    print("=" * 78)
    print(f"测试数据: {test_data_path}")
    print(f"调试模式: {'前 {} 条'.format(debug_limit) if debug_limit else '全部数据'}")
    print(f"LLM Baseline: {'跳过' if skip_llm else f'DeepSeek R1 ({MODEL_NAME})'}")
    print(f"API Base URL: {BASE_URL}")
    print("=" * 78)
    
    try:
        df = pd.read_csv(test_data_path)
        print(f"[成功] 加载 {len(df)} 条数据")
    except FileNotFoundError:
        print(f"[错误] 找不到文件: {test_data_path}")
        return
    except Exception as e:
        print(f"[错误] 加载数据失败: {e}")
        return
    
    if debug_limit:
        df = df.head(debug_limit)
        print(f"[调试] 仅处理前 {debug_limit} 条数据")
    
    print("\n[初始化] 加载 HypeTree 模型...")
    try:
        hypetree = HypeTree(big_blind=10, model_path='bluff_gnn.pth')
        print("[成功] HypeTree 模型加载完成")
    except Exception as e:
        print(f"[错误] HypeTree 模型加载失败: {e}")
        return
    
    results, start_idx = load_checkpoint(TEMP_CSV_PATH)
    errors = []
    
    if start_idx >= len(df):
        print(f"[完成] 所有 {len(df)} 条数据已处理完成")
    else:
        print(f"\n[开始] 批量推理 (从第 {start_idx + 1} 条开始)...")
        print("-" * 78)
        
        pbar = tqdm(
            df.iloc[start_idx:].iterrows(), 
            total=len(df) - start_idx,
            desc="Processing",
            unit="hands"
        )
        
        for idx, row in pbar:
            actual_idx = start_idx + idx if isinstance(idx, int) else idx
            
            pbar.set_postfix({
                'idx': actual_idx,
                'hype_ok': sum(1 for r in results if r.get('hype_success')),
                'llm_ok': sum(1 for r in results if r.get('llm_success'))
            })
            
            result = {
                'row_id': actual_idx,
                'game_state': f"{row.get('holding', '')} | Board: {row.get('board_flop', '')} {row.get('board_turn', '')} {row.get('board_turn.1', '')} | Pot: {row.get('pot_size', 0)} | {row.get('evaluation_at', '')}",
                'holding': row.get('holding', ''),
                'board_flop': row.get('board_flop', ''),
                'board_turn': row.get('board_turn', ''),
                'board_turn.1': row.get('board_turn.1', ''),
                'pot_size': row.get('pot_size', 0),
                'hero_position': row.get('hero_position', ''),
                'aggressor_position': row.get('aggressor_position', ''),
                'evaluation_at': row.get('evaluation_at', ''),
                'available_moves': row.get('available_moves', ''),
                'optimal_action': row.get('correct_decision', ''),
                'optimal_explanation': row.get('explanation', ''),
                'is_bluff': row.get('is_bluff', 0)
            }
            
            try:
                hype_result = get_hypetree_decision(hypetree, row)
                result.update(hype_result)
            except Exception as e:
                result.update({
                    'hype_action': 'Error',
                    'hype_amount': 0,
                    'hype_explanation': f'Exception: {str(e)}',
                    'hype_success': False,
                    'gnn_bluff_prob': None
                })
                errors.append((actual_idx, 'HypeTree', str(e)))
            
            if not skip_llm:
                try:
                    llm_result = get_llm_cot_baseline(row, api_key)
                    result.update(llm_result)
                except Exception as e:
                    result.update({
                        'llm_action': 'Error',
                        'llm_explanation': f'Exception: {str(e)}',
                        'llm_success': False,
                        'llm_model': MODEL_NAME
                    })
                    errors.append((actual_idx, 'LLM', str(e)))
            else:
                result.update({
                    'llm_action': 'Skipped',
                    'llm_explanation': 'LLM skipped by user',
                    'llm_success': False,
                    'llm_model': 'N/A'
                })
            
            results.append(result)
            
            if len(results) % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(results, TEMP_CSV_PATH)
        
        pbar.close()
    
    print("-" * 78)
    
    results_df = pd.DataFrame(results)
    
    accuracy = calculate_accuracy(results_df)
    
    print("\n" + "=" * 78)
    print("测试完成 - 统计结果")
    print("=" * 78)
    print(f"总测试数: {accuracy['total']}")
    print(f"HypeTree 准确率: {accuracy['hype_accuracy']:.2%}")
    if not skip_llm and accuracy['llm_total'] > 0:
        print(f"LLM (DeepSeek R1) 准确率: {accuracy['llm_accuracy']:.2%} (共 {accuracy['llm_total']} 条成功)")
    print(f"错误数: {len(errors)}")
    
    if errors:
        print("\n错误详情 (前5条):")
        for idx, source, err in errors[:5]:
            print(f"  Row {idx} [{source}]: {err[:80]}...")
    
    results_df.to_csv(FINAL_CSV_PATH, index=False, encoding='utf-8-sig')
    print(f"\n[完成] 结果已保存到: {FINAL_CSV_PATH}")
    
    if os.path.exists(TEMP_CSV_PATH):
        os.remove(TEMP_CSV_PATH)
        print(f"[清理] 临时文件已删除: {TEMP_CSV_PATH}")
    
    print("=" * 78)
    
    return results_df


def main():
    parser = argparse.ArgumentParser(description='HypeTree 批量测试脚本')
    parser.add_argument('--debug', type=int, default=None, 
                        help='调试模式：仅处理前N条数据')
    parser.add_argument('--skip-llm', action='store_true', 
                        help='跳过 LLM Baseline 调用')
    parser.add_argument('--data', type=str, default='test_data.csv',
                        help='测试数据文件路径')
    parser.add_argument('--api-key', type=str, default=None,
                        help='DeepSeek API Key (或设置 API_KEY 变量)')
    
    args = parser.parse_args()
    
    api_key = args.api_key or API_KEY or os.environ.get('DEEPSEEK_API_KEY', None)
    
    if not args.skip_llm and not api_key:
        print("[警告] 未提供 API Key，LLM Baseline 将被跳过")
        print("[提示] 请在代码顶部设置 API_KEY 变量，或使用 --api-key 参数")
        print("[提示] 或设置环境变量 DEEPSEEK_API_KEY")
        print()
    
    run_batch_inference(
        test_data_path=args.data,
        debug_limit=args.debug,
        skip_llm=args.skip_llm,
        api_key=api_key
    )


if __name__ == '__main__':
    main()
