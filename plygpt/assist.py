import chess

DEPTH = 3
MARGIN = 100
MATE = 100_000

VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def evaluate(board):
    score = 0
    for piece in board.piece_map().values():
        value = VALUE[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def order_key(board, move):
    if not board.is_capture(move):
        return 0
    victim = board.piece_type_at(move.to_square) or chess.PAWN
    attacker = board.piece_type_at(move.from_square)
    return VALUE[attacker] - 10 * VALUE[victim]


def ordered(board, moves):
    return sorted(moves, key=lambda move: order_key(board, move))


def captures(board):
    return ordered(board, (m for m in board.legal_moves if board.is_capture(m)))


def quiesce(board, alpha, beta):
    best = evaluate(board)
    if best >= beta:
        return best
    alpha = max(alpha, best)
    for move in captures(board):
        board.push(move)
        score = -quiesce(board, -beta, -alpha)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def negamax(board, depth, alpha, beta):
    if board.is_checkmate():
        return -MATE - depth
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta)
    best = -2 * MATE
    for move in ordered(board, board.legal_moves):
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def safe_moves(board, moves):
    # `moves` come best-first (by the model). Each move is searched with a window
    # that only reaches down to `best - MARGIN - 1`: a move that falls below it is
    # dropped as soon as it is refuted, and its score (an upper bound) is never
    # within MARGIN of the best, so the final filter drops it too.
    scores = {}
    best = -2 * MATE
    for move in moves:
        board.push(move)
        scores[move] = -negamax(board, DEPTH - 1, -2 * MATE, MARGIN + 1 - best)
        board.pop()
        best = max(best, scores[move])
    return {m for m, s in scores.items() if s >= best - MARGIN}, best
