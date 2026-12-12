import json
import random
import sys
import time

import chess
import torch
import torch.nn.functional as F

from .assist import MATE, safe_moves
from .config import BOS, DEVICE, PAD, cfg, set_seed
from .model import load_checkpoint
from .util import log

ROW = (
    "info string | {move:<5} | {model:<8} | {conf:>4} | {assist:<6} | "
    "{kept:>7} | {eval:>7} | {ms:>5} | {played}"
)
HEADER = ROW.format(
    move="move",
    model="model",
    conf="conf",
    assist="assist",
    kept="kept",
    eval="eval",
    ms="ms",
    played="played",
)


class Engine:
    def __init__(self, model, vocab):
        self.model = model
        self.vocab = vocab
        self.tokens = []
        self.past = None

    def next_logits(self, game_moves):
        ids = [BOS] + [self.vocab.get(m, PAD) for m in game_moves]
        ids = ids[-self.model.arch["context_len"] :]
        keep = 0
        for a, b in zip(self.tokens, ids):
            if a != b:
                break
            keep += 1
        keep = min(keep, len(ids) - 1)
        x = torch.tensor([ids[keep:]], dtype=torch.long, device=DEVICE)
        autocast = torch.autocast(
            DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"
        )
        with torch.inference_mode(), autocast:
            past = (
                [(k[:, :, :keep], v[:, :, :keep]) for k, v in self.past]
                if keep
                else None
            )
            logits, self.past = self.model.step(x, past)
        self.tokens = ids
        return logits[0, -1].float()

    def assist(self, board, legal, scores):
        top = scores.argmax().item()
        confidence = F.softmax(scores, dim=0).max().item()
        row = dict(
            model=board.san(legal[top][1]),
            conf=f"{confidence:.2f}",
            assist="off",
            kept="-",
            eval="-",
            ms="-",
        )
        if not cfg.inference.assist:
            return legal, scores, row

        start = time.perf_counter()
        by_score = scores.argsort(descending=True).tolist()
        safe, best = safe_moves(board, [legal[i][1] for i in by_score])
        kept = [i for i, (_, move) in enumerate(legal) if move in safe]
        row.update(
            assist="on",
            kept=f"{len(kept)}/{len(legal)}",
            eval="mate" if abs(best) > MATE // 2 else f"{best:+d}cp",
            ms=f"{(time.perf_counter() - start) * 1000:.0f}",
        )
        return [legal[i] for i in kept], scores[kept], row

    def best_move(self, board, game_moves):
        moves = list(board.legal_moves)
        logits = self.next_logits(game_moves)

        legal = []
        for move in moves:
            token_id = self.vocab.get(board.san(move).rstrip("+#"))
            if token_id is not None:
                legal.append((token_id, move))
        if not legal:
            return random.choice(moves).uci()

        scores = logits[torch.tensor([t for t, _ in legal], device=DEVICE)]
        legal, scores, row = self.assist(board, legal, scores)

        temperature = cfg.inference.temperature
        if temperature <= 0.0:
            idx = scores.argmax().item()
        else:
            idx = torch.multinomial(F.softmax(scores / temperature, dim=0), 1).item()
        move = legal[idx][1]

        if len(game_moves) < 2:
            print(HEADER)
        side = "w" if board.turn == chess.WHITE else "b"
        print(
            ROW.format(
                move=f"{board.fullmove_number}{side}", played=board.san(move), **row
            )
        )
        return move.uci()


def parse_position(parts):
    board = chess.Board()
    i = 1
    if parts[i : i + 1] == ["startpos"]:
        i += 1
    elif parts[i : i + 1] == ["fen"]:
        board = chess.Board(" ".join(parts[i + 1 : i + 7]))
        i += 7

    game_moves = []
    if parts[i : i + 1] == ["moves"]:
        for uci in parts[i + 1 :]:
            move = chess.Move.from_uci(uci)
            game_moves.append(board.san(move).rstrip("+#"))
            board.push(move)
    return board, game_moves


def set_option(parts):
    if "name" not in parts or "value" not in parts:
        return
    name_idx, value_idx = parts.index("name") + 1, parts.index("value")
    name = " ".join(parts[name_idx:value_idx]).lower()
    if name not in ("temperature", "assist"):
        return
    value = " ".join(parts[value_idx + 1 :])
    try:
        number = float(value)
        if name == "assist" and number not in (0, 1):
            raise ValueError
        setattr(cfg.inference, name, number)
        log(f"{name.capitalize()}: {number}")
    except ValueError:
        log(f"ERROR: invalid {name} {value!r}")


def load_engine(model_path, vocab_path):
    with open(vocab_path) as f:
        vocab = json.load(f)
    log(f"Loading {model_path} ...")
    model = load_checkpoint(model_path)
    log(f"Vocab: {len(vocab):,} tokens (padded to {model.tok_emb.num_embeddings:,})")
    log(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")
    log("Ready")
    return Engine(model, vocab)


def uci_loop(model_path, vocab_path):
    board = chess.Board()
    game_moves = []
    engine = None

    for line in sys.stdin:
        cmd = line.strip()
        if not cmd:
            continue

        if cmd == "uci":
            print("id name PlyGPT")
            print("id author Antonio Pelusi")
            print(
                f"option name Temperature type string default {cfg.inference.temperature}"
            )
            print(
                f"option name Assist type spin default {cfg.inference.assist} "
                "min 0 max 1"
            )
            print("uciok", flush=True)
            engine = engine or load_engine(model_path, vocab_path)
        elif cmd.startswith("setoption"):
            set_option(cmd.split())
        elif cmd == "isready":
            print("readyok")
        elif cmd == "ucinewgame":
            board, game_moves = chess.Board(), []
        elif cmd.startswith("position"):
            board, game_moves = parse_position(cmd.split())
        elif cmd.startswith("go"):
            print(f"bestmove {engine.best_move(board, game_moves)}")
        elif cmd == "quit":
            break

        sys.stdout.flush()


def run_inference(model_path, vocab_path):
    set_seed(cfg.train.seed)
    uci_loop(model_path, vocab_path)
