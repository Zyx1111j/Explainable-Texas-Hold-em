import pandas as pd
import torch
from torch_geometric.data import HeteroData
import re
from typing import List, Tuple, Optional


# ============================================================
# 特征编码常量
# ============================================================

POSITION_MAP = {
    'BTN': 1.0, 'CO': 2.0, 'HJ': 3.0, 'UTG': 4.0, 
    'SB': 5.0, 'BB': 6.0, 'IP': 1.0, 'OOP': 0.0
}

STAGE_MAP = {
    'preflop': 0.0, 'flop': 1.0, 'turn': 2.0, 'river': 3.0
}

MAX_POT_SIZE = 200.0


# ============================================================
# 扑克牌解析函数
# ============================================================

def parse_card(card_str: str) -> Optional[Tuple[float, float]]:
    """
    解析单张扑克牌字符串为特征向量
    
    Args:
        card_str: 牌字符串，如 "Ah", "Tc", "9s", "2d"
    
    Returns:
        (rank_norm, suit_norm) 特征元组，解析失败返回 None
    """
    if not card_str or len(card_str) < 2:
        return None
    
    card_str = card_str.strip()
    
    rank_map = {
        '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
        'T': 10, 't': 10, 'J': 11, 'j': 11, 'Q': 12, 'q': 12,
        'K': 13, 'k': 13, 'A': 14, 'a': 14
    }
    
    suit_map = {
        's': 4, 'S': 4, 'h': 3, 'H': 3, 'd': 2, 'D': 2, 'c': 1, 'C': 1
    }
    
    if len(card_str) == 2:
        rank_char = card_str[0]
        suit_char = card_str[1]
    elif len(card_str) == 3:
        rank_char = card_str[0]
        suit_char = card_str[2]
    else:
        return None
    
    rank = rank_map.get(rank_char)
    suit = suit_map.get(suit_char)
    
    if rank is None or suit is None:
        return None
    
    return (rank / 14.0, suit / 4.0)


def parse_hand_string(hand_str: str) -> List[str]:

    if not isinstance(hand_str, str) or not hand_str.strip():
        return []
    
    pattern = r'([2-9TJQKAtjqka][hdcsHDSC])'
    return re.findall(pattern, hand_str.strip())


def parse_board_string(board_str: str) -> List[str]:
    """解析公共牌字符串为牌列表"""
    return parse_hand_string(board_str)


# ============================================================
# 玩家特征提取函数
# ============================================================

def extract_player_features(row: pd.Series) -> Tuple[List[float], List[float]]:
  
    pot_size = float(row.get('pot_size', 0))
    pot_size_norm = min(pot_size / MAX_POT_SIZE, 1.0)
    
    hero_position = str(row.get('hero_position', 'IP')).upper()
    is_ip = 1.0 if hero_position == 'IP' else 0.0
    
    position_code = POSITION_MAP.get(hero_position, 0.0) / 6.0
    
    aggressor_position = str(row.get('aggressor_position', '')).upper()
    is_aggressor = 1.0 if aggressor_position == hero_position else 0.0
    
    evaluation_at = str(row.get('evaluation_at', 'flop')).lower()
    stage_flop = 1.0 if evaluation_at == 'flop' else 0.0
    stage_turn = 1.0 if evaluation_at == 'turn' else 0.0
    stage_river = 1.0 if evaluation_at == 'river' else 0.0
    
    has_initiative = is_aggressor
    
    hero_features = [
        pot_size_norm,
        is_ip,
        is_aggressor,
        stage_flop,
        stage_turn,
        stage_river,
        position_code,
        has_initiative
    ]
    
    villain_is_ip = 0.0 if is_ip == 1.0 else 1.0
    villain_position_code = (6.0 - position_code * 6.0) / 6.0 if position_code > 0 else 0.5
    villain_is_aggressor = 1.0 - is_aggressor if aggressor_position else 0.5
    villain_has_initiative = villain_is_aggressor
    
    villain_features = [
        pot_size_norm,
        villain_is_ip,
        villain_is_aggressor,
        stage_flop,
        stage_turn,
        stage_river,
        villain_position_code,
        villain_has_initiative
    ]
    
    return hero_features, villain_features


# ============================================================
# 图构建函数
# ============================================================

def create_hetero_data(
    hole_cards: List[str],
    board_cards: List[str],
    is_bluff: int,
    hero_features: List[float],
    villain_features: List[float]
) -> HeteroData:
 
    data = HeteroData()
    
    all_cards = hole_cards + board_cards
    card_features = []
    for card_str in all_cards:
        features = parse_card(card_str)
        card_features.append(list(features) if features else [0.0, 0.0])
    
    if not card_features:
        card_features = [[0.0, 0.0], [0.0, 0.0]]
    
    data['card'].x = torch.tensor(card_features, dtype=torch.float)
    
    player_features = [hero_features, villain_features]
    data['player'].x = torch.tensor(player_features, dtype=torch.float)
    
    num_hole_cards = len(hole_cards)
    if num_hole_cards > 0:
        data['card', 'private', 'player'].edge_index = torch.tensor(
            [list(range(num_hole_cards)), [0] * num_hole_cards], dtype=torch.long
        )
    else:
        data['card', 'private', 'player'].edge_index = torch.tensor([[], []], dtype=torch.long)
    
    num_board_cards = len(board_cards)
    if num_board_cards > 0:
        board_indices = list(range(num_hole_cards, num_hole_cards + num_board_cards))
        data['card', 'public', 'player'].edge_index = torch.tensor(
            [board_indices * 2, [0] * num_board_cards + [1] * num_board_cards], dtype=torch.long
        )
    else:
        data['card', 'public', 'player'].edge_index = torch.tensor([[], []], dtype=torch.long)
    
    data.y = torch.tensor([is_bluff], dtype=torch.float)
    
    return data


def convert_df_to_graphs(df: pd.DataFrame) -> List[HeteroData]:
 
    graph_list = []
    
    for idx, row in df.iterrows():
        try:
            hole_cards = parse_hand_string(str(row.get('holding', '')))
            
            board_cards = []
            for col in ['board_flop', 'board_turn', 'board_turn.1']:
                val = str(row.get(col, ''))
                if val and val != 'nan':
                    for card in parse_board_string(val):
                        if card not in board_cards:
                            board_cards.append(card)
            
            is_bluff = int(row.get('is_bluff', 0))
            
            hero_features, villain_features = extract_player_features(row)
            
            graph = create_hetero_data(
                hole_cards, board_cards, is_bluff,
                hero_features, villain_features
            )
            graph_list.append(graph)
            
        except Exception as e:
            print(f"警告: 第 {idx} 行解析失败: {e}")
            continue
    
    return graph_list


def print_graph_info(data: HeteroData, title: str = "图信息"):
 
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    print(f"\n图的元数据 (metadata):")
    print(f"  节点类型: {data.node_types}")
    print(f"  边类型: {data.edge_types}")
    
    print(f"\n节点特征:")
    print(f"  card.x 形状: {data['card'].x.shape}")
    print(f"  card.x 内容:\n{data['card'].x}")
    print(f"\n  player.x 形状: {data['player'].x.shape}")
    print(f"  player.x 内容:\n{data['player'].x}")
    
    print(f"\n边索引:")
    print(f"  ('card', 'private', 'player').edge_index 形状: {data['card', 'private', 'player'].edge_index.shape}")
    print(f"  ('card', 'public', 'player').edge_index 形状: {data['card', 'public', 'player'].edge_index.shape}")
    
    print(f"\n全局标签:")
    print(f"  y: {data.y}")


# ============================================================
# 测试代码
# ============================================================

def main():
    """主函数 - 测试代码"""
    print("="*60)
    print("德州扑克数据转 PyG 异构图测试 (含真实玩家特征)")
    print("="*60)
    
    test_data = {
        'holding': ['AhKd', '8s8c', 'Tc9c'],
        'board_flop': ['Ts9s2c', '', '6s8d7c'],
        'board_turn': ['Js', '', 'Js'],
        'board_turn.1': ['', '', '2s'],
        'pot_size': [45, 6, 14],
        'hero_position': ['IP', 'OOP', 'IP'],
        'aggressor_position': ['IP', 'OOP', ''],
        'evaluation_at': ['turn', 'flop', 'river'],
        'is_bluff': [1, 0, 0]
    }
    
    df_test = pd.DataFrame(test_data)
    
    print("\n测试数据:")
    print(df_test[['holding', 'board_flop', 'pot_size', 'hero_position', 'evaluation_at', 'is_bluff']])
    
    print("\n开始转换...")
    graph_list = convert_df_to_graphs(df_test)
    
    print(f"\n成功转换 {len(graph_list)} 张图")
    
    for i, g in enumerate(graph_list):
        print_graph_info(g, f"测试图 {i+1}")
    
    print("\n" + "="*60)
    print("维度验证汇总")
    print("="*60)
    for i, g in enumerate(graph_list):
        print(f"\n图 {i+1}:")
        print(f"  card 节点数: {g['card'].x.shape[0]}")
        print(f"  card 特征维度: {g['card'].x.shape[1]}")
        print(f"  player 节点数: {g['player'].x.shape[0]}")
        print(f"  player 特征维度: {g['player'].x.shape[1]}")
        print(f"  private 边数: {g['card', 'private', 'player'].edge_index.shape[1]}")
        print(f"  public 边数: {g['card', 'public', 'player'].edge_index.shape[1]}")
        print(f"  标签 y: {g.y.item()}")


if __name__ == '__main__':
    main()
