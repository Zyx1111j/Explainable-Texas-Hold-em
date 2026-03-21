import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from typing import Dict, Union, Optional

from convert_to_graph import convert_df_to_graphs


# ============================================================
# 模型定义 (与 train.py 保持一致)
# ============================================================

class HeteroGNNConv(nn.Module):
 
    def __init__(self, in_channels_src, in_channels_dst, out_channels):
        super().__init__()
        self.lin_src = nn.Linear(in_channels_src, out_channels, bias=False)
        self.lin_dst = nn.Linear(in_channels_dst, out_channels, bias=False)
        self.lin_self = nn.Linear(in_channels_dst, out_channels, bias=True)
    
    def forward(self, x_src, x_dst, edge_index):
        num_dst = x_dst.size(0)
        
        out = self.lin_self(x_dst)
        
        if edge_index.size(1) > 0:
            src, dst = edge_index
            msg = self.lin_src(x_src[src])
            
            aggr = torch.zeros(num_dst, msg.size(1), device=msg.device)
            aggr.index_add_(0, dst, msg)
            
            count = torch.zeros(num_dst, 1, device=msg.device)
            count.index_add_(0, dst, torch.ones(dst.size(0), 1, device=msg.device))
            count = count.clamp(min=1)
            
            aggr = aggr / count
            
            out = out + aggr
        
        return out


class HeteroGNN(nn.Module):
  
    
    def __init__(self, hidden_channels: int = 64, card_in_channels: int = 2, player_in_channels: int = 8):
        super().__init__()
        
        self.card_lin = nn.Linear(card_in_channels, hidden_channels)
        self.player_lin = nn.Linear(player_in_channels, hidden_channels)
        
        self.conv1_private = HeteroGNNConv(hidden_channels, hidden_channels, hidden_channels)
        self.conv1_public = HeteroGNNConv(hidden_channels, hidden_channels, hidden_channels)
        
        self.conv2_private = HeteroGNNConv(hidden_channels, hidden_channels, hidden_channels)
        self.conv2_public = HeteroGNNConv(hidden_channels, hidden_channels, hidden_channels)
        
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
    
    def forward(self, x_dict, edge_index_dict):
        x_card = self.card_lin(x_dict['card'])
        x_player = self.player_lin(x_dict['player'])
        
        private_edge = edge_index_dict[('card', 'private', 'player')]
        public_edge = edge_index_dict[('card', 'public', 'player')]
        
        msg_private = self.conv1_private(x_card, x_player, private_edge)
        msg_public = self.conv1_public(x_card, x_player, public_edge)
        
        x_player_new = F.relu(msg_private + msg_public)
        x_player_new = self.bn1(x_player_new)
        x_player_new = F.dropout(x_player_new, p=0.3, training=self.training)
        
        msg_private2 = self.conv2_private(x_card, x_player_new, private_edge)
        msg_public2 = self.conv2_public(x_card, x_player_new, public_edge)
        
        x_player_final = F.relu(msg_private2 + msg_public2)
        x_player_final = self.bn2(x_player_final)
        
        return x_player_final


class BluffDetector(nn.Module):
 
    def __init__(self, hidden_channels: int = 64, card_in_channels: int = 2, player_in_channels: int = 8):
        super().__init__()
        
        self.gnn = HeteroGNN(
            hidden_channels=hidden_channels,
            card_in_channels=card_in_channels,
            player_in_channels=player_in_channels
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels // 2, 1)
        )
    
    def forward(self, x_dict, edge_index_dict):
        player_embed = self.gnn(x_dict, edge_index_dict)
        
        hero_embed = player_embed[0::2]
        
        out = self.classifier(hero_embed)
        
        return out.squeeze(-1)


# ============================================================
# 推理函数
# ============================================================

def load_niu_model(model_path: str = 'bluff_gnn.pth', device: str = None) -> BluffDetector:
   
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    checkpoint = torch.load(model_path, map_location=device)
    
    hidden_channels = checkpoint.get('hidden_channels', 64)
    card_in_channels = checkpoint.get('card_in_channels', 2)
    player_in_channels = checkpoint.get('player_in_channels', 8)
    
    model = BluffDetector(
        hidden_channels=hidden_channels,
        card_in_channels=card_in_channels,
        player_in_channels=player_in_channels
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()
    
    print(f"模型加载成功: {model_path}")
    print(f"  设备: {device}")
    print(f"  隐藏层维度: {hidden_channels}")
    print(f"  Card 输入维度: {card_in_channels}")
    print(f"  Player 输入维度: {player_in_channels}")
    
    return model


def predict_bluff_probability(
    model: BluffDetector, 
    single_game_state: Union[Dict, pd.Series],
    return_details: bool = False
) -> Union[float, tuple]:
    
    device = next(model.parameters()).device
    
    if isinstance(single_game_state, pd.Series):
        df = pd.DataFrame([single_game_state])
    elif isinstance(single_game_state, dict):
        df = pd.DataFrame([single_game_state])
    else:
        raise TypeError(f"不支持的输入类型: {type(single_game_state)}，请使用 dict 或 pandas Series")
    
    graph_list = convert_df_to_graphs(df)
    
    if len(graph_list) == 0:
        raise ValueError("图数据转换失败，请检查输入字段是否完整")
    
    graph = graph_list[0]
    graph = graph.to(device)
    
    with torch.no_grad():
        logits = model(graph.x_dict, graph.edge_index_dict)
        
        probability = torch.sigmoid(logits).item()
    
    if return_details:
        details = {
            'probability': probability,
            'logits': logits.item(),
            'holding': single_game_state.get('holding', ''),
            'board_flop': single_game_state.get('board_flop', ''),
            'pot_size': single_game_state.get('pot_size', 0),
            'hero_position': single_game_state.get('hero_position', ''),
            'evaluation_at': single_game_state.get('evaluation_at', ''),
            'card_features': graph['card'].x.tolist(),
            'player_features': graph['player'].x.tolist()
        }
        return probability, details
    
    return probability


def predict_batch(
    model: BluffDetector,
    game_states: pd.DataFrame
) -> list:
    
    device = next(model.parameters()).device
    
    graph_list = convert_df_to_graphs(game_states)
    
    if len(graph_list) == 0:
        raise ValueError("图数据转换失败")
    
    probabilities = []
    
    with torch.no_grad():
        for graph in graph_list:
            graph = graph.to(device)
            logits = model(graph.x_dict, graph.edge_index_dict)
            prob = torch.sigmoid(logits).item()
            probabilities.append(prob)
    
    return probabilities


# ============================================================
# 测试代码
# ============================================================

def main():
    """主函数 - 测试推理模块"""
    print("="*60)
    print("德州扑克诈唬检测 GNN 模型推理测试")
    print("="*60)
    
    print("\n" + "-"*60)
    print("1. 加载模型")
    print("-"*60)
    
    try:
        model = load_niu_model('bluff_gnn.pth')
    except FileNotFoundError:
        print("错误: 找不到模型文件 'bluff_gnn.pth'")
        print("请先运行 train.py 进行模型训练")
        return
    
    print("\n" + "-"*60)
    print("2. 测试单样本推理 (从 test_data.csv 读取)")
    print("-"*60)
    
    try:
        test_df = pd.read_csv('test_data.csv')
        sample_row = test_df.iloc[0]
        
        print(f"\n测试数据:")
        print(f"  手牌: {sample_row['holding']}")
        print(f"  公共牌: {sample_row['board_flop']}")
        print(f"  底池: ${sample_row['pot_size']}")
        print(f"  位置: {sample_row['hero_position']}")
        print(f"  阶段: {sample_row['evaluation_at']}")
        print(f"  真实标签: {'诈唬' if sample_row['is_bluff'] == 1 else '非诈唬'}")
        
        prob, details = predict_bluff_probability(model, sample_row, return_details=True)
        
        print(f"\n预测结果:")
        print(f"  诈唬概率: {prob:.2%}")
        print(f"  Logits值: {details['logits']:.4f}")
        
        if prob > 0.6:
            prediction = "诈唬"
        elif prob > 0.4:
            prediction = "不确定"
        else:
            prediction = "非诈唬"
        
        print(f"  预测分类: {prediction}")
        
    except FileNotFoundError:
        print("test_data.csv 不存在，使用 Mock 数据进行测试...")
        
        mock_state = {
            'holding': 'AhKh',
            'board_flop': 'Ts9s2c',
            'board_turn': 'Js',
            'board_turn.1': '',
            'pot_size': 45,
            'hero_position': 'IP',
            'aggressor_position': 'IP',
            'evaluation_at': 'turn',
            'is_bluff': 1
        }
        
        print(f"\nMock 测试数据:")
        print(f"  手牌: {mock_state['holding']}")
        print(f"  公共牌: {mock_state['board_flop']}")
        print(f"  底池: ${mock_state['pot_size']}")
        print(f"  位置: {mock_state['hero_position']}")
        print(f"  阶段: {mock_state['evaluation_at']}")
        
        prob = predict_bluff_probability(model, mock_state)
        
        print(f"\n预测结果:")
        print(f"  诈唬概率: {prob:.2%}")
    
    print("\n" + "-"*60)
    print("3. 测试多种场景")
    print("-"*60)
    
    test_cases = [
        {
            'name': '强牌场景 (AA)',
            'holding': 'AhAd',
            'board_flop': 'Ks7h2c',
            'board_turn': '',
            'board_turn.1': '',
            'pot_size': 30,
            'hero_position': 'IP',
            'aggressor_position': 'IP',
            'evaluation_at': 'flop'
        },
        {
            'name': '弱牌场景 (72o)',
            'holding': '7h2d',
            'board_flop': 'AsKsQh',
            'board_turn': 'Ts',
            'board_turn.1': '',
            'pot_size': 50,
            'hero_position': 'OOP',
            'aggressor_position': 'IP',
            'evaluation_at': 'turn'
        },
        {
            'name': '听牌场景 (同花听牌)',
            'holding': 'JhTh',
            'board_flop': 'Ah8h3c',
            'board_turn': '2h',
            'board_turn.1': '',
            'pot_size': 60,
            'hero_position': 'IP',
            'aggressor_position': 'OOP',
            'evaluation_at': 'turn'
        }
    ]
    
    print(f"\n{'场景':<20} {'手牌':<10} {'位置':<8} {'阶段':<8} {'诈唬概率':<10}")
    print("-"*60)
    
    for case in test_cases:
        prob = predict_bluff_probability(model, case)
        print(f"{case['name']:<20} {case['holding']:<10} {case['hero_position']:<8} "
              f"{case['evaluation_at']:<8} {prob:.2%}")
    
    print("\n" + "="*60)
    print("推理测试完成！")
    print("="*60)
    
    print("\n使用示例:")
    print("-"*60)
    print("""
from niu_inference import load_niu_model, predict_bluff_probability

# 加载模型
model = load_niu_model('bluff_gnn.pth')

# 准备游戏状态
game_state = {
    'holding': 'AhKh',
    'board_flop': 'Ts9s2c',
    'board_turn': 'Js',
    'pot_size': 45,
    'hero_position': 'IP',
    'aggressor_position': 'IP',
    'evaluation_at': 'turn'
}

# 预测诈唬概率
prob = predict_bluff_probability(model, game_state)
print(f"诈唬概率: {prob:.2%}")
""")


if __name__ == '__main__':
    main()
