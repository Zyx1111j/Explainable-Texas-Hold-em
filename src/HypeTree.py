import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional
from poker_game import Card, Rank, Suit, PokerHand, HandEvaluation, HandRank, GameAction, GameState, PlayerAction
from itertools import combinations

from niu_inference import load_niu_model, predict_bluff_probability

STACK_DEPTH_THRESHOLD = 40
BLUFF_THRESHOLD = 0.70
BLUFF_THRESHOLD_AGGRESSIVE = 0.85
MONSTER_HANDS_PREFLOP = [
    {'A', 'A'}, {'K', 'K'}, {'Q', 'Q'}, {'J', 'J'}, {'T', 'T'},
    {'A', 'K'}, {'A', 'Q'}, {'A', 'J'}
]

@dataclass
class NodeResult:
    passed: bool
    suggestion: str
    reason: str
    confidence: float = 1.0
    details: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}

class DecisionNode(ABC):
    def __init__(self, name: str):
        self.name = name
        self.next_node: Optional['DecisionNode'] = None
    
    @abstractmethod
    def evaluate(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> NodeResult:
        pass
    
    def set_next(self, node: 'DecisionNode') -> 'DecisionNode':
        self.next_node = node
        return node

class IsMonsterHandNode(DecisionNode):
    def __init__(self):
        super().__init__("IsMonsterHandNode")
    
    def evaluate(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> NodeResult:
        ranks = [card.rank for card in hole_cards]
        suited = hole_cards[0].suit == hole_cards[1].suit
        rank_values = sorted([r.value for r in ranks], reverse=True)
        
        is_monster = False
        hand_type = ""
        
        if game_state.betting_round == "preflop":
            rank_set = set(r.value for r in ranks)
            
            if len(rank_set) == 1 and max(rank_set) >= 10:
                is_monster = True
                rank_name = {14: "AA", 13: "KK", 12: "QQ", 11: "JJ", 10: "TT"}
                hand_type = rank_name.get(max(rank_set), "高对子")
            elif rank_set == {14, 13}:
                is_monster = True
                hand_type = "AKs" if suited else "AKo"
            elif rank_set == {14, 12} and suited:
                is_monster = True
                hand_type = "AQs"
        else:
            all_cards = hole_cards + game_state.community_cards
            hand_eval = self._get_best_hand(all_cards)
            
            if hand_eval.rank.value >= HandRank.THREE_OF_A_KIND.value:
                is_monster = True
                hand_type = hand_eval.rank.name.replace("_", " ").title()
        
        if is_monster:
            return NodeResult(
                passed=True,
                suggestion="激进打法，主动加注建立底池",
                reason=f"检测到强牌: {hand_type}",
                confidence=0.95,
                details={"hand_type": hand_type, "is_monster": True}
            )
        else:
            high_card = max(rank_values)
            high_card_name = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}.get(high_card, str(high_card))
            return NodeResult(
                passed=False,
                suggestion="需进一步评估",
                reason=f"非强牌，高牌 {high_card_name}",
                confidence=0.8,
                details={"hand_type": "非强牌", "is_monster": False, "high_card": high_card}
            )
    
    def _get_best_hand(self, cards: List[Card]) -> HandEvaluation:
        best_hand = None
        for five_cards in combinations(cards, 5):
            evaluation = PokerHand.evaluate(list(five_cards))
            if best_hand is None or evaluation > best_hand:
                best_hand = evaluation
        return best_hand

class CheckStackDepthNode(DecisionNode):
    def __init__(self, big_blind: int = 10):
        super().__init__("CheckStackDepthNode")
        self.big_blind = big_blind
    
    def evaluate(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> NodeResult:
        my_chips = game_state.player_chips.get(player_name, 0)
        num_bb = my_chips / self.big_blind
        
        is_deep = num_bb > STACK_DEPTH_THRESHOLD
        
        if is_deep:
            return NodeResult(
                passed=True,
                suggestion="有足够筹码进行操作",
                reason=f"深筹码 ({num_bb:.1f} BB)",
                confidence=0.9,
                details={"num_bb": num_bb, "chips": my_chips, "is_deep": True}
            )
        else:
            return NodeResult(
                passed=False,
                suggestion="筹码不足，需保守操作",
                reason=f"短筹码 ({num_bb:.1f} BB)",
                confidence=0.9,
                details={"num_bb": num_bb, "chips": my_chips, "is_deep": False}
            )

class BluffGNNNode(DecisionNode):
    def __init__(self, gnn_model):
        super().__init__("BluffGNNNode")
        self.gnn_model = gnn_model
    
    def _convert_to_inference_format(
        self, 
        game_state: GameState, 
        hole_cards: List[Card], 
        player_name: str
    ) -> Dict[str, Any]:
        suit_to_std = {
            Suit.SPADES: 's', Suit.HEARTS: 'h', 
            Suit.DIAMONDS: 'd', Suit.CLUBS: 'c'
        }
        rank_to_std = {
            Rank.TWO: '2', Rank.THREE: '3', Rank.FOUR: '4', Rank.FIVE: '5',
            Rank.SIX: '6', Rank.SEVEN: '7', Rank.EIGHT: '8', Rank.NINE: '9',
            Rank.TEN: 'T', Rank.JACK: 'J', Rank.QUEEN: 'Q', Rank.KING: 'K', Rank.ACE: 'A'
        }
        
        def card_to_std(card: Card) -> str:
            return f"{rank_to_std.get(card.rank, 'X')}{suit_to_std.get(card.suit, 'x')}"
        
        holding = ''.join(card_to_std(card) for card in hole_cards)
        
        board_flop = ''
        board_turn = ''
        board_turn_1 = ''
        
        if game_state.community_cards:
            if len(game_state.community_cards) >= 3:
                board_flop = ''.join(card_to_std(card) for card in game_state.community_cards[:3])
            if len(game_state.community_cards) >= 4:
                board_turn = card_to_std(game_state.community_cards[3])
            if len(game_state.community_cards) >= 5:
                board_turn_1 = card_to_std(game_state.community_cards[4])
        
        hero_position = 'IP'
        if hasattr(game_state, 'to_act') and game_state.to_act == player_name:
            active_players = game_state.active_players
            if len(active_players) >= 2:
                my_idx = active_players.index(player_name) if player_name in active_players else -1
                if my_idx > 0:
                    hero_position = 'OOP'
        
        aggressor_position = ''
        if game_state.current_bet > 0:
            aggressor_position = 'IP' if hero_position == 'OOP' else 'OOP'
        
        evaluation_at = game_state.betting_round if game_state.betting_round else 'flop'
        
        return {
            'holding': holding,
            'board_flop': board_flop,
            'board_turn': board_turn,
            'board_turn.1': board_turn_1,
            'pot_size': game_state.pot_size,
            'hero_position': hero_position,
            'aggressor_position': aggressor_position,
            'evaluation_at': evaluation_at
        }
    
    def evaluate(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> NodeResult:
        try:
            inference_input = self._convert_to_inference_format(game_state, hole_cards, player_name)
            
            bluff_prob = predict_bluff_probability(self.gnn_model, inference_input)
            
            should_bluff = bluff_prob > BLUFF_THRESHOLD
            
            if should_bluff:
                return NodeResult(
                    passed=True,
                    suggestion="适合诈唬，可尝试加注",
                    reason=f"高诈唬概率 ({bluff_prob:.1%} > 阈值 {BLUFF_THRESHOLD:.0%})",
                    confidence=bluff_prob,
                    details={
                        "bluff_prob": bluff_prob, 
                        "threshold": BLUFF_THRESHOLD, 
                        "should_bluff": True,
                        "model_source": "trained_gnn"
                    }
                )
            else:
                return NodeResult(
                    passed=False,
                    suggestion="不建议诈唬",
                    reason=f"低诈唬概率 ({bluff_prob:.1%} < 阈值 {BLUFF_THRESHOLD:.0%})",
                    confidence=1 - bluff_prob,
                    details={
                        "bluff_prob": bluff_prob, 
                        "threshold": BLUFF_THRESHOLD, 
                        "should_bluff": False,
                        "model_source": "trained_gnn"
                    }
                )
                
        except Exception as e:
            return NodeResult(
                passed=False,
                suggestion="GNN推理失败，默认不诈唬",
                reason=f"模型推理异常: {str(e)}",
                confidence=0.5,
                details={
                    "bluff_prob": 0.0, 
                    "threshold": BLUFF_THRESHOLD, 
                    "should_bluff": False,
                    "error": str(e),
                    "model_source": "fallback"
                }
            )

class CheckPotOddsNode(DecisionNode):
    def __init__(self, big_blind: int = 10):
        super().__init__("CheckPotOddsNode")
        self.big_blind = big_blind
    
    def _calculate_equity(self, hole_cards: List[Card], community_cards: List[Card]) -> float:
        if not community_cards:
            ranks = [card.rank.value for card in hole_cards]
            suited = hole_cards[0].suit == hole_cards[1].suit
            
            if len(set(ranks)) == 1:
                pair_strength = {14: 0.85, 13: 0.82, 12: 0.80, 11: 0.78, 10: 0.75}
                return pair_strength.get(max(ranks), 0.70)
            elif max(ranks) >= 13:
                return 0.65 if suited else 0.60
            elif max(ranks) >= 11:
                return 0.55 if suited else 0.50
            else:
                return 0.40
        else:
            all_cards = hole_cards + community_cards
            best_hand = None
            for five_cards in combinations(all_cards, 5):
                evaluation = PokerHand.evaluate(list(five_cards))
                if best_hand is None or evaluation > best_hand:
                    best_hand = evaluation
            
            rank_strength = best_hand.rank.value / 10.0
            return min(0.95, rank_strength)
    
    def evaluate(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> NodeResult:
        my_chips = game_state.player_chips.get(player_name, 0)
        to_call = game_state.current_bet
        
        equity = self._calculate_equity(hole_cards, game_state.community_cards)
        
        if to_call == 0:
            return NodeResult(
                passed=True,
                suggestion="可CHECK或主动下注",
                reason="无需跟注，可免费看牌",
                confidence=0.8,
                details={
                    "to_call": 0,
                    "pot_size": game_state.pot_size,
                    "equity": equity,
                    "pot_odds": 0,
                    "ev": "N/A",
                    "is_positive_ev": True
                }
            )
        
        pot_odds = to_call / (game_state.pot_size + to_call)
        ev = equity - pot_odds
        is_positive_ev = equity > pot_odds
        
        if is_positive_ev:
            return NodeResult(
                passed=True,
                suggestion="赔率有利，值得投入",
                reason=f"正EV (+{ev:.1%}): 胜率 {equity:.1%} > 赔率 {pot_odds:.1%}",
                confidence=min(0.95, equity),
                details={
                    "to_call": to_call,
                    "pot_size": game_state.pot_size,
                    "equity": equity,
                    "pot_odds": pot_odds,
                    "ev": ev,
                    "is_positive_ev": True
                }
            )
        else:
            return NodeResult(
                passed=False,
                suggestion="赔率不利，不应跟注",
                reason=f"负EV ({ev:.1%}): 胜率 {equity:.1%} < 赔率 {pot_odds:.1%}",
                confidence=min(0.95, 1 - equity),
                details={
                    "to_call": to_call,
                    "pot_size": game_state.pot_size,
                    "equity": equity,
                    "pot_odds": pot_odds,
                    "ev": ev,
                    "is_positive_ev": False
                }
            )

class HypeTree:
    def __init__(self, big_blind: int = 10, model_path: str = 'bluff_gnn.pth'):
        self.big_blind = big_blind
        
        self.gnn_model = load_niu_model(model_path)
        
        self.monster_node = IsMonsterHandNode()
        self.stack_node = CheckStackDepthNode(big_blind)
        self.bluff_node = BluffGNNNode(self.gnn_model)
        self.odds_node = CheckPotOddsNode(big_blind)
        
        self.monster_node.set_next(self.stack_node)
        self.stack_node.set_next(self.bluff_node)
        self.bluff_node.set_next(self.odds_node)
        
        self.node_order = [
            self.monster_node,
            self.stack_node,
            self.bluff_node,
            self.odds_node
        ]
    
    def get_decision(self, game_state: GameState, hole_cards: List[Card], player_name: str) -> Tuple[GameAction, int, str]:
        results = []
        
        for node in self.node_order:
            result = node.evaluate(game_state, hole_cards, player_name)
            results.append((node.name, result))
        
        action, amount, explanation = self._make_final_decision(
            game_state, hole_cards, player_name, results
        )
        
        report = self._generate_report(game_state, hole_cards, player_name, results, action, amount, explanation)
        
        return action, amount, report
    
    def _make_final_decision(self, game_state: GameState, hole_cards: List[Card], 
                            player_name: str, results: List[Tuple[str, NodeResult]]) -> Tuple[GameAction, int, str]:
        monster_result = results[0][1]
        stack_result = results[1][1]
        bluff_result = results[2][1]
        odds_result = results[3][1]
        
        my_chips = game_state.player_chips.get(player_name, 0)
        current_bet = game_state.current_bet
        to_call = current_bet
        can_check = (to_call == 0)
        
        bluff_prob = bluff_result.details.get("bluff_prob", 0)
        is_positive_ev = odds_result.passed and odds_result.details.get("is_positive_ev", False)
        is_deep_stack = stack_result.passed
        
        equity = odds_result.details.get("equity", 0.5)
        ev = odds_result.details.get("ev", 0)
        pot_odds = odds_result.details.get("pot_odds", 0)
        
        STRONG_EQUITY_THRESHOLD = 0.65
        MARGINAL_EQUITY_THRESHOLD = 0.42
        STRONG_EV_THRESHOLD = 0.10
        STRICT_BLUFF_THRESHOLD = 0.80
        VALUE_BET_THRESHOLD = 0.75
        
        adjusted_equity = equity
        if bluff_prob > 0.6:
            adjusted_equity = min(1.0, equity + (bluff_prob - 0.6) * 0.08)
        
        if monster_result.passed:
            hand_type = monster_result.details.get('hand_type', '未知')
            if can_check:
                amount = max(self.big_blind * 3, int(game_state.pot_size * 0.66))
                return GameAction.RAISE, min(amount, my_chips), f"[L1] 绝对坚果牌价值下注 ({hand_type})"
            else:
                if adjusted_equity > STRONG_EQUITY_THRESHOLD:
                    amount = game_state.current_bet * 2
                    return GameAction.RAISE, min(amount, my_chips), f"[L1] 强牌加注 ({hand_type}, equity {equity:.0%})"
                else:
                    return GameAction.CALL, 0, f"[L1] 强牌跟注控制底池 ({hand_type})"
        
        if bluff_prob > STRICT_BLUFF_THRESHOLD:
            if can_check:
                amount = max(self.big_blind * 2, int(game_state.pot_size * 0.5))
                return GameAction.RAISE, min(amount, my_chips), f"[L2] 高概率诈唬下注 (概率 {bluff_prob:.1%})"
            else:
                amount = game_state.current_bet * 2
                return GameAction.RAISE, min(amount, my_chips), f"[L2] 高概率诈唬加注 (概率 {bluff_prob:.1%})"
        
        if is_positive_ev:
            if can_check:
                if adjusted_equity > STRONG_EQUITY_THRESHOLD:
                    amount = max(self.big_blind * 2, int(game_state.pot_size * 0.5))
                    return GameAction.RAISE, min(amount, my_chips), f"[L3] 价值下注: 高胜率 ({equity:.0%})"
                elif bluff_prob > VALUE_BET_THRESHOLD:
                    amount = max(self.big_blind * 2, int(game_state.pot_size * 0.5))
                    return GameAction.RAISE, min(amount, my_chips), f"[L3] 价值下注: 诈唬概率较高 ({bluff_prob:.1%})"
                else:
                    return GameAction.CHECK, 0, f"[L3] 免费看牌: 胜率中等 ({equity:.0%})"
            else:
                if not is_deep_stack:
                    if ev > STRONG_EV_THRESHOLD:
                        return GameAction.CALL, 0, f"[L3] 短筹码但EV极高跟注 (EV +{ev:.1%})"
                    return GameAction.FOLD, 0, f"[L3] 短筹码弃牌: 虽赔率合适但筹码太浅"
                else:
                    if adjusted_equity > STRONG_EQUITY_THRESHOLD and ev > STRONG_EV_THRESHOLD:
                        amount = game_state.current_bet * 2
                        return GameAction.RAISE, min(amount, my_chips), f"[L3] 价值加注: 高胜率高EV ({equity:.0%}, EV +{ev:.1%})"
                    return GameAction.CALL, 0, f"[L3] 标准跟注: 筹码健康且赔率合适 (EV +{ev:.1%})"
        
        if can_check:
            return GameAction.CHECK, 0, f"[L4] 免费看牌兜底 (equity {equity:.0%})"
        
        if adjusted_equity > MARGINAL_EQUITY_THRESHOLD and is_deep_stack and ev > -0.03:
            return GameAction.CALL, 0, f"[L4] 边缘跟注: equity接近赔率 ({equity:.0%} vs {pot_odds:.0%})"
        
        return GameAction.FOLD, 0, f"[L5] 弃牌兜底: 赔率不佳 (equity {equity:.0%} < pot_odds {pot_odds:.0%})"
    
    def _generate_report(self, game_state: GameState, hole_cards: List[Card], 
                        player_name: str, results: List[Tuple[str, NodeResult]],
                        action: GameAction, amount: int, explanation: str) -> str:
        lines = []
        lines.append("=" * 78)
        lines.append("                        HypeTree 决策分析报告")
        lines.append("=" * 78)
        
        hole_str = ' '.join(str(card) for card in hole_cards)
        community_str = ' '.join(str(card) for card in game_state.community_cards) if game_state.community_cards else "无"
        
        lines.append(f"玩家: {player_name} | 阶段: {game_state.betting_round} | 底池: ${game_state.pot_size} | 当前下注: ${game_state.current_bet}")
        lines.append(f"手牌: {hole_str} | 公牌: {community_str}")
        lines.append("")
        lines.append("┌" + "─" * 76 + "┐")
        lines.append("│ 节点评估链" + " " * 64 + "│")
        lines.append("├" + "─" * 76 + "┤")
        
        for i, (node_name, result) in enumerate(results, 1):
            node_display = node_name
            if "BluffGNN" in node_name:
                node_display = f"{node_name} (NIU神经网络)"
            
            lines.append(f"│ [{i}] {node_display}")
            
            if node_name == "IsMonsterHandNode":
                hand_type = result.details.get("hand_type", "未知")
                is_monster = result.details.get("is_monster", False)
                lines.append(f"│     ├─ 输入: 手牌 [{hole_str}]" + (f", 公牌 [{community_str}]" if game_state.community_cards else ""))
                lines.append(f"│     ├─ 判断: {hand_type}")
                lines.append(f"│     ├─ 结果: {'✓ 强牌' if is_monster else '✗ 非强牌'}")
            elif node_name == "CheckStackDepthNode":
                num_bb = result.details.get("num_bb", 0)
                chips = result.details.get("chips", 0)
                is_deep = result.details.get("is_deep", False)
                lines.append(f"│     ├─ 输入: 筹码 ${chips}, 大盲 ${self.big_blind}")
                lines.append(f"│     ├─ 判断: {num_bb:.1f} BB")
                lines.append(f"│     ├─ 结果: {'✓ 深筹码' if is_deep else '✗ 短筹码'}")
            elif node_name == "BluffGNNNode":
                bluff_prob = result.details.get("bluff_prob", 0)
                threshold = result.details.get("threshold", 0.6)
                should_bluff = result.details.get("should_bluff", False)
                lines.append(f"│     ├─ 输入: 状态向量 [NIU编码]")
                lines.append(f"│     ├─ 判断: 诈唬概率 {bluff_prob:.1%}")
                lines.append(f"│     ├─ 结果: {'✓ 高诈唬概率' if should_bluff else '✗ 低诈唬概率'} (阈值 {threshold:.0%})")
            elif node_name == "CheckPotOddsNode":
                to_call = result.details.get("to_call", 0)
                pot_size = result.details.get("pot_size", 0)
                equity = result.details.get("equity", 0)
                pot_odds = result.details.get("pot_odds", 0)
                ev = result.details.get("ev", 0)
                is_positive = result.details.get("is_positive_ev", True)
                lines.append(f"│     ├─ 输入: 跟注 ${to_call}, 底池 ${pot_size}, 胜率 {equity:.1%}")
                if to_call == 0:
                    lines.append(f"│     ├─ 判断: 无需跟注，可免费看牌")
                    lines.append(f"│     ├─ 结果: ✓ 正EV")
                else:
                    lines.append(f"│     ├─ 判断: 底池赔率 {pot_odds:.1%} vs 胜率 {equity:.1%}")
                    ev_str = f"+{ev:.1%}" if isinstance(ev, float) else str(ev)
                    lines.append(f"│     ├─ 结果: {'✓ 正EV (' + ev_str + ')' if is_positive else '✗ 负EV (' + ev_str + ')'}")
            
            lines.append(f"│     └─ 建议: {result.suggestion}")
            
            if i < len(results):
                lines.append("├" + "─" * 76 + "┤")
        
        lines.append("└" + "─" * 76 + "┘")
        lines.append("")
        lines.append("=" * 78)
        
        action_str = action.value.upper()
        if action == GameAction.RAISE and amount > 0:
            action_str = f"RAISE ${amount}"
        elif action == GameAction.CALL:
            action_str = f"CALL ${game_state.current_bet}"
        
        lines.append(f"│ 最终决策: {action_str}")
        lines.append(f"│ 决策解释: {explanation}")
        lines.append("=" * 78)
        
        return "\n".join(lines)

class HypeTreePlayer:
    def __init__(self, name: str = "HypeTree-Player", big_blind: int = 10, model_path: str = 'bluff_gnn.pth'):
        self.name = name
        self.big_blind = big_blind
        self.hype_tree = HypeTree(big_blind, model_path)
        self.total_hands = 0
        self.hands_won = 0
        self.total_winnings = 0
        self.last_explanation = ""
    
    async def make_decision(self, game_state: GameState, hole_cards: List[Card]) -> PlayerAction:
        action, amount, report = self.hype_tree.get_decision(
            game_state, hole_cards, self.name
        )
        self.last_explanation = report
        print(report)
        return PlayerAction(action, amount)
    
    def get_last_explanation(self) -> str:
        return self.last_explanation
    
    def set_last_explanation(self, explanation: str):
        self.last_explanation = explanation
