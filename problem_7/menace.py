import random
from collections import defaultdict, Counter

# Tic-Tac-Toe helpers
WIN_LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]

def empty_board():
    return [" "] * 9

def print_board(board):
    rows = ["|".join(board[i:i+3]) for i in range(0, 9, 3)]
    print("\n-----\n".join(rows))

def check_winner(board):
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None

def is_full(board):
    return all(cell != " " for cell in board)


# MENACE: Matchbox Educable Noughts And Crosses Engine
class MenaceAgent:
    def __init__(self, player="X"):
        self.player = player            # 'X' or 'O'; we'll use 'X' as the opener
        self.boxes = defaultdict(dict)  # state_string -> {move_index: bead_count}
        self.history = []               # list of (state_string, move_index) for current game

        # From Table 2 in the paper: stage-of-play -> initial replicates
        # stage is 1, 3, 5, 7 for MENACE moves as opening player
        self.stage_beads = {
            1: 4,
            3: 3,
            5: 2,
            7: 1,
        }

    def _board_to_state(self, board):
        return "".join(board)

    def _stage_of_play(self, board):
        moves_played = sum(1 for c in board if c != " ")
        # MENACE moves roughly on moves 1,3,5,7
        stage = moves_played + 1
        # clamp to nearest of {1,3,5,7}
        for s in [1, 3, 5, 7]:
            if stage <= s:
                return s
        return 7

    def _init_box_if_needed(self, board):
        state = self._board_to_state(board)
        if state in self.boxes:
            return

        stage = self._stage_of_play(board)
        base_beads = self.stage_beads.get(stage, 1)

        legal_moves = [i for i, c in enumerate(board) if c == " "]
        box = {}
        for mv in legal_moves:
            box[mv] = base_beads

        # If somehow no legal moves (shouldn't happen when MENACE is queried):
        if not box:
            # Put one bead everywhere as fallback
            box = {i: 1 for i in range(9) if board[i] == " "}

        self.boxes[state] = box

    def choose_move(self, board):
        self._init_box_if_needed(board)
        state = self._board_to_state(board)
        box = self.boxes[state]

        # legal moves & their beads
        moves = list(box.keys())
        beads = [box[m] for m in moves]

        # if all beads are zero (degenerate), fall back to uniform
        if sum(beads) == 0:
            move = random.choice(moves)
        else:
            move = random.choices(moves, weights=beads, k=1)[0]

        # record this for later reinforcement
        self.history.append((state, move))
        return move

    def reinforce(self, result):
        if result == "win":
            delta = 3
        elif result == "draw":
            delta = 1
        else:  # 'loss'
            delta = -1

        for state, move in self.history:
            box = self.boxes[state]
            if move not in box:
                # should not happen, but be safe
                box[move] = 0

            if delta > 0:
                box[move] += delta
            else:
                # remove bead, but keep min at 0 (no negative beads)
                box[move] = max(0, box[move] - 1)

        # clear history for next game
        self.history = []


# Simple opponent: random legal move
def random_opponent_move(board):
    legal = [i for i, c in enumerate(board) if c == " "]
    return random.choice(legal) if legal else None


# Play a single game MENACE vs random opponent
def play_game(menace, verbose=False):
    board = empty_board()
    current = "X"

    while True:
        if current == menace.player:
            move = menace.choose_move(board)
        else:
            move = random_opponent_move(board)

        if move is None:
            break  # no moves (should be draw)

        board[move] = current

        winner = check_winner(board)
        if winner is not None:
            if verbose:
                print_board(board)
            if winner == menace.player:
                result = "win"
            else:
                result = "loss"
            menace.reinforce(result)
            return result

        if is_full(board):
            if verbose:
                print_board(board)
            menace.reinforce("draw")
            return "draw"

        current = "O" if current == "X" else "X"


# Train MENACE for many games vs random opponent
def train_menace(num_games=5000, verbose_every=0):
    menace = MenaceAgent(player="X")
    stats = Counter()

    for g in range(1, num_games + 1):
        result = play_game(menace, verbose=False)
        stats[result] += 1

        if verbose_every and g % verbose_every == 0:
            print(f"After {g} games: {stats}")

    print(f"Final stats after {num_games} games: {stats}")
    total = sum(stats.values())
    for k, v in stats.items():
        print(f"{k}: {v} ({v/total:.3f})")

    return menace, stats

if __name__ == "__main__":
    # Example: train MENACE for 5000 games vs random player
    menace, stats = train_menace(num_games=2000, verbose_every=500)
