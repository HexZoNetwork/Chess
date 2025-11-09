#!/usr/bin/env python3
"""
chess_ai_full_onefile.py

Single-file terminal (ASCII) chess AI "AlphaZero-mini double" (safe edition):
- PyTorch neural net (policy+value) with two hidden layers
- MCTS that queries the net for policy/value (no training/weight updates in this file)
- Modes: human (20 games), selfplay (AI vs AI parallel), play (challenge loaded model)
- Multi-threaded self-play using ThreadPoolExecutor(max_workers=5)
- Auto-save of model and game logs every N games
- Detects checkmate, stalemate, and tags "brilliant/excellent/blunder" by value delta

Safe edition notes:
- This script runs self-play and collects data but does NOT perform reinforcement learning or
  automatic weight updates. The neural network is used as an evaluator/policy guide only.
- You can use the produced games.json for offline training externally if desired.

Dependencies:
pip install torch python-chess numpy

Run examples:
python3 chess_ai_full_onefile.py --mode human
python3 chess_ai_full_onefile.py --mode selfplay --threads 5 --games 20
python3 chess_ai_full_onefile.py --mode play

"""

import argparse
import chess
import chess.pgn
import json
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- Config ---------------------------------
MODEL_PATH = "model.pth"
GAMES_PATH = "games.json"
AUTO_SAVE_INTERVAL = 5  # auto-save every N self-play games
DEFAULT_THREADS = 5
DEFAULT_MCTS_SIMS = 100  # doubled-setting relative to a lightweight default

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------- Utilities --------------------------------

def now_ms():
    return int(time.time() * 1000)


def board_to_tensor(board: chess.Board) -> torch.FloatTensor:
    """Simple 8x8x12 one-hot encoding (channels: [Pw, Nw, Bw, Rw, Qw, Kw, Pb, Nb, Bb, Rb, Qb, Kb])"""
    piece_map = board.piece_map()
    tensor = np.zeros((12, 8, 8), dtype=np.float32)
    for sq, piece in piece_map.items():
        row = 7 - (sq // 8)
        col = sq % 8
        idx = None
        symbol = piece.symbol()
        if symbol == 'P': idx = 0
        elif symbol == 'N': idx = 1
        elif symbol == 'B': idx = 2
        elif symbol == 'R': idx = 3
        elif symbol == 'Q': idx = 4
        elif symbol == 'K': idx = 5
        elif symbol == 'p': idx = 6
        elif symbol == 'n': idx = 7
        elif symbol == 'b': idx = 8
        elif symbol == 'r': idx = 9
        elif symbol == 'q': idx = 10
        elif symbol == 'k': idx = 11
        if idx is not None:
            tensor[idx, row, col] = 1.0
    return torch.from_numpy(tensor).unsqueeze(0)  # shape 1x12x8x8


def ascii_board(board: chess.Board) -> str:
    ranks = []
    for r in range(7, -1, -1):
        row = []
        for c in range(8):
            piece = board.piece_at(r * 8 + c)
            row.append(piece.symbol() if piece else '.')
        ranks.append(f"{r+1} " + ' '.join(row))
    ranks.append("  a b c d e f g h")
    return '\n'.join(ranks)


# -------------------------- Neural Net --------------------------------

class ChessNet(nn.Module):
    """Policy + Value head network. Two hidden conv layers then heads.
    This is not trained in this script; it's used as an evaluator/policy guide.
    """
    def __init__(self):
        super().__init__()
        # Input: 12x8x8
        self.conv1 = nn.Conv2d(12, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        # policy head
        self.policy_conv = nn.Conv2d(128, 32, kernel_size=1)
        self.policy_fc = nn.Linear(32 * 8 * 8, 4672)  # 4672 > legal moves (we'll mask)
        # value head
        self.value_conv = nn.Conv2d(128, 16, kernel_size=1)
        self.value_fc1 = nn.Linear(16 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape: B x 12 x 8 x 8
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        # policy
        p = F.relu(self.policy_conv(x))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)  # logits across move-space
        # value
        v = F.relu(self.value_conv(x))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return p, v


def load_model(path: str) -> ChessNet:
    net = ChessNet().to(DEVICE)
    if os.path.exists(path):
        try:
            state = torch.load(path, map_location=DEVICE)
            net.load_state_dict(state)
            print(f"[model] Loaded model from {path}")
        except Exception as e:
            print(f"[model] Failed to load model: {e}")
    else:
        print("[model] No existing model file; using random-init model")
    net.eval()
    return net


def save_model(net: ChessNet, path: str) -> None:
    try:
        torch.save(net.state_dict(), path)
        print(f"[model] Saved model to {path}")
    except Exception as e:
        print(f"[model] Failed to save model: {e}")


# -------------------------- MCTS ---------------------------------------

@dataclass
class MCTSNode:
    board_fen: str
    parent: Optional['MCTSNode'] = None
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: Dict[str, 'MCTSNode'] = field(default_factory=dict)
    is_expanded: bool = False

    def value(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits


class MCTS:
    def __init__(self, net: ChessNet, sims: int = DEFAULT_MCTS_SIMS, c_puct: float = 1.0):
        self.net = net
        self.sims = sims
        self.c_puct = c_puct
        self.lock = threading.Lock()

    def search(self, board: chess.Board) -> Dict[str, float]:
        root = MCTSNode(board_fen=board.fen())
        for _ in range(self.sims):
            self._simulate(root, board.copy())
        # return move -> visit count probability
        probs = {move: node.visits for move, node in root.children.items()}
        total = sum(probs.values())
        if total == 0:
            # fallback uniform
            return {m: 1.0 / len(list(board.legal_moves)) for m in list(board.legal_moves)}
        return {m: v / total for m, v in probs.items()}

    def _simulate(self, root: MCTSNode, board: chess.Board) -> float:
        node = root
        path = [node]
        board_local = board
        # selection
        while node.is_expanded and node.children:
            best_score = -float('inf')
            best_move = None
            best_child = None
            for mv, child in node.children.items():
                ucb = child.value() + self.c_puct * child.prior * math.sqrt(node.visits + 1) / (1 + child.visits)
                if ucb > best_score:
                    best_score = ucb
                    best_move = mv
                    best_child = child
            if best_move is None:
                break
            board_local.push_san(best_move)
            node = best_child
            path.append(node)
        # expansion
        if not node.is_expanded:
            if board_local.is_game_over():
                value = self._terminal_value(board_local)
            else:
                value, priors = self._evaluate(board_local)
                # create children
                for move, p in priors.items():
                    child_board = board_local.copy()
                    try:
                        child_board.push_san(move)
                    except Exception:
                        continue
                    node.children[move] = MCTSNode(board_fen=child_board.fen(), parent=node, prior=p)
                node.is_expanded = True
            # backpropagate value
            self._backpropagate(path, value)
            return value
        else:
            # leaf node
            if board_local.is_game_over():
                value = self._terminal_value(board_local)
            else:
                value, _ = self._evaluate(board_local)
            self._backpropagate(path, value)
            return value

    def _terminal_value(self, board: chess.Board) -> float:
        # from the current player's perspective: +1 win for white, -1 for black
        if board.is_checkmate():
            # winner is the opposite side to move
            return -1.0 if board.turn == chess.WHITE else 1.0
        else:
            # draw/stalemate
            return 0.0

    def _evaluate(self, board: chess.Board) -> Tuple[float, Dict[str, float]]:
        # Use the net to get policy logits and value.
        tensor = board_to_tensor(board).to(DEVICE)
        with torch.no_grad():
            logits, value = self.net(tensor)
        logits = logits.cpu().numpy().flatten()
        value = float(value.cpu().numpy().flatten()[0])
        # map legal moves to logits
        legal = list(board.legal_moves)
        if not legal:
            return value, {}
        move_strs = [board.san(m) for m in legal]
        # naive mapping: take first len(legal) logits
        # More robust mapping requires move-indexing, but we keep simple masking
        raw = logits[: len(legal)]
        # softmax
        exps = np.exp(raw - np.max(raw))
        priors = exps / (exps.sum() + 1e-8)
        priors_map = {move_strs[i]: float(priors[i]) for i in range(len(legal))}
        return value, priors_map

    def _backpropagate(self, path: List[MCTSNode], value: float) -> None:
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value if node.parent is None or True else value


# ----------------------- Game & Evaluation -----------------------------

@dataclass
class MoveRecord:
    san: str
    side: str
    value_before: float
    value_after: float
    time_ms: int


@dataclass
class GameRecord:
    moves: List[MoveRecord] = field(default_factory=list)
    result: str = "*"
    winner: Optional[str] = None
    duration_ms: int = 0


def detect_move_quality(value_before: float, value_after: float) -> str:
    delta = value_after - value_before
    # thresholds tuned heuristically
    if delta >= 0.8:
        return "brilliant"
    if delta >= 0.4:
        return "excellent"
    if delta <= -0.8:
        return "blunder"
    if delta <= -0.4:
        return "inaccuracy"
    return "normal"


# ----------------------- Modes & Loops -------------------------------

class ChessAIApp:
    def __init__(self, model_path=MODEL_PATH, games_path=GAMES_PATH, threads=DEFAULT_THREADS, sims=DEFAULT_MCTS_SIMS):
        self.model_path = model_path
        self.games_path = games_path
        self.threads = threads
        self.sims = sims
        self.net = load_model(self.model_path)
        self.mcts = MCTS(self.net, sims=self.sims)
        self.games_lock = threading.Lock()
        self.games_logged = self._load_games()
        self.selfplay_counter = 0

    def _load_games(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.games_path):
            try:
                with open(self.games_path, 'r') as f:
                    data = json.load(f)
                print(f"[games] Loaded {len(data)} games from {self.games_path}")
                return data
            except Exception as e:
                print(f"[games] Failed to load games: {e}")
        return []

    def _save_games(self) -> None:
        try:
            with open(self.games_path, 'w') as f:
                json.dump(self.games_logged, f, indent=2)
            print(f"[games] Saved {len(self.games_logged)} games to {self.games_path}")
        except Exception as e:
            print(f"[games] Failed to save games: {e}")

    def _auto_save(self):
        save_model(self.net, self.model_path)
        self._save_games()

    # ----------------- Human mode -----------------
    def human_mode(self, games_target: int = 20):
        print("Human mode: play against the AI. Input moves in SAN (e.g., e4, Nf3, O-O).")
        for g in range(games_target):
            print(f"\n=== HUMAN GAME {g+1}/{games_target} ===")
            game_record = GameRecord()
            board = chess.Board()
            start_ms = now_ms()
            while not board.is_game_over():
                print(ascii_board(board))
                if board.turn == chess.WHITE:
                    # human plays white
                    human_move = input("Your move (SAN): ").strip()
                    try:
                        board.push_san(human_move)
                    except Exception as e:
                        print(f"Invalid move: {e}")
                        continue
                else:
                    # AI move
                    ti = now_ms()
                    probs = self.mcts.search(board)
                    # pick highest prob move
                    best_move = max(probs.items(), key=lambda x: x[1])[0]
                    # record value before/after by using net
                    v_before, _ = self.mcts._evaluate(board)
                    board.push_san(best_move)
                    v_after, _ = self.mcts._evaluate(board)
                    mv_time = now_ms() - ti
                    game_record.moves.append(MoveRecord(san=best_move, side='b', value_before=v_before, value_after=v_after, time_ms=mv_time))
                    print(f"AI plays: {best_move}  (took {mv_time} ms)")
            end_ms = now_ms()
            game_record.duration_ms = end_ms - start_ms
            if board.is_checkmate():
                winner = 'white' if board.turn == chess.BLACK else 'black'
                game_record.result = '1-0' if winner == 'white' else '0-1'
                game_record.winner = winner
            else:
                game_record.result = '1/2-1/2'
            # append to games_logged
            with self.games_lock:
                self.games_logged.append(self._serialize_game(board, game_record))
            print(f"Game finished: {game_record.result} in {game_record.duration_ms} ms")
            self._auto_save()

    # ----------------- Play mode -----------------
    def play_mode(self):
        print("Play mode: challenge the loaded model. You can choose side: w or b")
        side = input("Choose side (w/b): ").strip().lower()
        human_is_white = side != 'b'
        board = chess.Board()
        while not board.is_game_over():
            print(ascii_board(board))
            if board.turn == chess.WHITE and human_is_white or board.turn == chess.BLACK and not human_is_white:
                human_move = input("Your move (SAN): ").strip()
                try:
                    board.push_san(human_move)
                except Exception as e:
                    print(f"Invalid move: {e}")
                    continue
            else:
                probs = self.mcts.search(board)
                best_move = max(probs.items(), key=lambda x: x[1])[0]
                print(f"AI plays: {best_move}")
                board.push_san(best_move)
        print("Final position:\n")
        print(ascii_board(board))
        if board.is_checkmate():
            winner = 'white' if board.turn == chess.BLACK else 'black'
            print(f"Checkmate! Winner: {winner}")
        else:
            print("Draw")

    # ----------------- Self-play mode -----------------
    def _selfplay_worker(self, seed: int, games_per_worker: int) -> List[Dict[str, Any]]:
        rand = random.Random(seed)
        results = []
        for gi in range(games_per_worker):
            board = chess.Board()
            rec = GameRecord()
            start_ms = now_ms()
            # alternate who starts randomly
            if rand.random() < 0.5:
                # do nothing, white starts
                pass
            while not board.is_game_over():
                ti = now_ms()
                probs = self.mcts.search(board)
                # choose move probabilistically by visit probs
                moves = list(probs.keys())
                probs_list = np.array([probs[m] for m in moves], dtype=np.float32)
                probs_list /= probs_list.sum()
                choice = rand.choice(range(len(moves))) if len(moves) == 1 else rand.choices(range(len(moves)), weights=probs_list, k=1)[0]
                chosen_move = moves[choice]
                # evaluate before/after values
                v_before, _ = self.mcts._evaluate(board)
                try:
                    board.push_san(chosen_move)
                except Exception:
                    # fallback: pick any legal move
                    legal = list(board.legal_moves)
                    if not legal:
                        break
                    chosen_move = board.san(legal[0])
                    board.push_san(chosen_move)
                v_after, _ = self.mcts._evaluate(board)
                mv_time = now_ms() - ti
                rec.moves.append(MoveRecord(san=chosen_move, side='w' if board.turn == chess.BLACK else 'b', value_before=v_before, value_after=v_after, time_ms=mv_time))
            end_ms = now_ms()
            rec.duration_ms = end_ms - start_ms
            if board.is_checkmate():
                winner = 'white' if board.turn == chess.BLACK else 'black'
                rec.result = '1-0' if winner == 'white' else '0-1'
                rec.winner = winner
            else:
                rec.result = '1/2-1/2'
            results.append(self._serialize_game(board, rec))
            # progress counter & auto-save
            with self.games_lock:
                self.games_logged.append(results[-1])
                self.selfplay_counter += 1
                if self.selfplay_counter % AUTO_SAVE_INTERVAL == 0:
                    print(f"[selfplay] Auto-save at {self.selfplay_counter} games")
                    self._auto_save()
        return results

    def selfplay_mode(self, total_games: int = 20):
        print(f"Self-play mode: launching {total_games} games using {self.threads} threads, {self.sims} sims per MCTS")
        games_per_thread = max(1, total_games // self.threads)
        leftovers = total_games - games_per_thread * self.threads
        seeds = [random.randint(1, 2**30) for _ in range(self.threads)]
        futures = []
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            for i in range(self.threads):
                gp = games_per_thread + (1 if i < leftovers else 0)
                futures.append(ex.submit(self._selfplay_worker, seeds[i], gp))
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    print(f"[selfplay] thread finished with {len(res)} games")
                except Exception as e:
                    print(f"[selfplay] thread failed: {e}")
        print(f"[selfplay] All threads complete. Total games in log: {len(self.games_logged)}")
        self._auto_save()

    # ----------------- Helpers -----------------
    def _serialize_game(self, final_board: chess.Board, rec: GameRecord) -> Dict[str, Any]:
        # convert GameRecord into JSON-friendly dict
        return {
            'moves': [{'san': m.san, 'side': m.side, 'value_before': m.value_before, 'value_after': m.value_after, 'time_ms': m.time_ms, 'quality': detect_move_quality(m.value_before, m.value_after)} for m in rec.moves],
            'result': rec.result,
            'winner': rec.winner,
            'duration_ms': rec.duration_ms,
            'final_fen': final_board.fen()
        }


# --------------------------- CLI --------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Chess AI single-file (safe edition)')
    parser.add_argument('--mode', choices=['human', 'selfplay', 'play'], default='play')
    parser.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    parser.add_argument('--games', type=int, default=20, help='Total games for selfplay or human mode')
    parser.add_argument('--sims', type=int, default=DEFAULT_MCTS_SIMS, help='MCTS simulation count per move')
    args = parser.parse_args()

    app = ChessAIApp(threads=min(5, max(1, args.threads)), sims=args.sims)

    if args.mode == 'human':
        app.human_mode(games_target=args.games)
    elif args.mode == 'selfplay':
        app.selfplay_mode(total_games=args.games)
    else:
        app.play_mode()


if __name__ == '__main__':
    main()
