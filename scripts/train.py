import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from typing import List

from convert_to_graph import convert_df_to_graphs

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 模型定义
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
# 训练和评估函数
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device):
    """训练一个 Epoch"""
    model.train()
    total_loss = 0
    
    for batch in loader:
        batch = batch.to(device)
        
        optimizer.zero_grad()
        
        out = model(batch.x_dict, batch.edge_index_dict)
        
        labels = batch.y.squeeze(-1)
        
        loss = criterion(out, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch.num_graphs
    
    avg_loss = total_loss / len(loader.dataset)
    
    return avg_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in loader:
        batch = batch.to(device)
        
        out = model(batch.x_dict, batch.edge_index_dict)
        labels = batch.y.squeeze(-1)
        
        loss = criterion(out, labels)
        
        total_loss += loss.item() * batch.num_graphs
        all_preds.extend(torch.sigmoid(out).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    
    import numpy as np
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.5
    
    pred_binary = (all_preds > 0.5).astype(float)
    accuracy = accuracy_score(all_labels, pred_binary)
    
    try:
        precision = precision_score(all_labels, pred_binary, zero_division=0)
    except:
        precision = 0.0
    
    try:
        recall = recall_score(all_labels, pred_binary, zero_division=0)
    except:
        recall = 0.0
    
    try:
        f1 = f1_score(all_labels, pred_binary, zero_division=0)
    except:
        f1 = 0.0
    
    return {
        'loss': avg_loss,
        'auc': auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def main():
    """主训练函数"""
    print("="*70)
    print("德州扑克诈唬检测 GNN 模型训练")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    print("\n" + "-"*70)
    print("1. 加载数据集")
    print("-"*70)
    
    train_df = pd.read_csv('train_data.csv')
    val_df = pd.read_csv('val_data.csv')
    
    print(f"训练集: {len(train_df)} 条")
    print(f"验证集: {len(val_df)} 条")
    
    train_bluff_ratio = train_df['is_bluff'].mean()
    print(f"\n训练集诈唬比例: {train_bluff_ratio:.2%}")
    
    pos_weight = (1 - train_bluff_ratio) / train_bluff_ratio
    print(f"正样本权重 (pos_weight): {pos_weight:.2f}")
    
    print("\n" + "-"*70)
    print("2. 转换为图数据")
    print("-"*70)
    
    print("正在转换训练集...")
    train_graphs = convert_df_to_graphs(train_df)
    print(f"成功转换 {len(train_graphs)} 张图")
    
    print("正在转换验证集...")
    val_graphs = convert_df_to_graphs(val_df)
    print(f"成功转换 {len(val_graphs)} 张图")
    
    if len(train_graphs) > 0:
        sample_graph = train_graphs[0]
        print(f"\n图结构验证:")
        print(f"  card 特征维度: {sample_graph['card'].x.shape[1]}")
        print(f"  player 特征维度: {sample_graph['player'].x.shape[1]}")
        print(f"  player 特征示例: {sample_graph['player'].x[0].tolist()}")
    else:
        print("错误: 没有成功转换任何图数据")
        return
    
    print("\n" + "-"*70)
    print("3. 创建 DataLoader")
    print("-"*70)
    
    batch_size = 64
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    
    print(f"Batch Size: {batch_size}")
    print(f"训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")
    
    print("\n" + "-"*70)
    print("4. 初始化模型")
    print("-"*70)
    
    hidden_channels = 64
    card_in_channels = sample_graph['card'].x.shape[1]
    player_in_channels = sample_graph['player'].x.shape[1]
    
    model = BluffDetector(
        hidden_channels=hidden_channels,
        card_in_channels=card_in_channels,
        player_in_channels=player_in_channels
    ).to(device)
    
    print(f"隐藏层维度: {hidden_channels}")
    print(f"Card 输入维度: {card_in_channels}")
    print(f"Player 输入维度: {player_in_channels}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    
    print(f"优化器: Adam (lr=0.001)")
    print(f"损失函数: BCEWithLogitsLoss (pos_weight={pos_weight:.2f})")
    
    print("\n" + "-"*70)
    print("5. 开始训练")
    print("-"*70)
    
    num_epochs = 20
    best_auc = 0.0
    
    print(f"\n{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Val AUC':<10} {'Val Acc':<10} {'Val F1':<10}")
    print("-"*70)
    
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        
        print(f"{epoch:<8} {train_loss:<12.4f} {val_metrics['loss']:<12.4f} "
              f"{val_metrics['auc']:<10.4f} {val_metrics['accuracy']:<10.4f} "
              f"{val_metrics['f1']:<10.4f}")
        
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_auc': best_auc,
                'hidden_channels': hidden_channels,
                'card_in_channels': card_in_channels,
                'player_in_channels': player_in_channels
            }, 'bluff_gnn_best.pth')
    
    print("\n" + "-"*70)
    print("6. 训练完成")
    print("-"*70)
    
    checkpoint = torch.load('bluff_gnn_best.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_metrics = evaluate(model, val_loader, criterion, device)
    
    print(f"\n最佳模型 (Epoch {checkpoint['epoch']}):")
    print(f"  Val Loss:     {final_metrics['loss']:.4f}")
    print(f"  Val AUC:      {final_metrics['auc']:.4f}")
    print(f"  Val Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  Val Precision: {final_metrics['precision']:.4f}")
    print(f"  Val Recall:   {final_metrics['recall']:.4f}")
    print(f"  Val F1:       {final_metrics['f1']:.4f}")
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'hidden_channels': hidden_channels,
        'card_in_channels': card_in_channels,
        'player_in_channels': player_in_channels,
        'final_metrics': final_metrics
    }, 'bluff_gnn.pth')
    
    print(f"\n模型已保存:")
    print(f"  最佳模型: bluff_gnn_best.pth")
    print(f"  最终模型: bluff_gnn.pth")
    
    print("\n" + "="*70)
    print("训练完成！")
    print("="*70)


if __name__ == '__main__':
    main()
