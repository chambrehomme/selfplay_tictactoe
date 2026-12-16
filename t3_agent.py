# -*- coding: utf-8 -*-
"""
Tic-Tac-Toe reinforcement learning agent (self-play, TD learning)

Implements the simple value-function method from Sutton & Barto,
"Reinforcement Learning", section 1.5 (pp. 7-10):

    V[s] <- V[s] + step_size * (V[s'] - V[s])

The model is a dictionary V that maps a board (string of length 9, see
t3_engine.py) to the estimated probability that X (the first player) wins
from that state. X therefore picks moves that MAXIMISE V, O picks moves that
MINIMISE V. Because both players share one value function, the agent learns
from games against itself, i.e. against an opponent that improves over time.
"""

import pickle
import random

import t3_engine as engine


# ---------------------------------------------------------------------------
# model handling
# ---------------------------------------------------------------------------

def new_model():
    """Return an empty model (all states get their initial value lazily)."""
    return {}


def save_model(model, file_name):
    """Store the MODEL (value dictionary) in FILE_NAME."""
    with open(file_name, 'wb') as f:
        pickle.dump(model, f)


def load_model(file_name):
    """Load a model previously stored with save_model()."""
    with open(file_name, 'rb') as f:
        return pickle.load(f)


# name used in the exercise sheet
Load_model = load_model


def initial_value(board):
    """
    Initial estimate for a state never seen before: 1 if X has won, 0 if O has
    won, 0.5 for a draw and 0.5 for every non-terminal state.
    """
    game_over, _, reward = engine.evaluate(board)
    if game_over:
        return (reward + 1) / 2.0  # +1 -> 1.0, 0 -> 0.5, -1 -> 0.0
    return 0.5


def get_value(model, board):
    """Return V[board], inserting the initial value if the state is new."""
    if board not in model:
        model[board] = initial_value(board)
    return model[board]


# ---------------------------------------------------------------------------
# acting
# ---------------------------------------------------------------------------

def possible_moves(board):
    """List of free fields (1-9)."""
    return [i + 1 for i in range(9) if board[i] == ' ']


def _greedy_moves(board, model, turn):
    """All moves that are optimal w.r.t. the model (ties kept for random tie-break)."""
    best_value = None
    best = []
    for field in possible_moves(board):
        value = get_value(model, engine.make_move(board, field, turn))
        if turn == 'O':
            value = -value  # O wants a LOW probability of X winning
        if best_value is None or value > best_value + 1e-12:
            best_value, best = value, [field]
        elif abs(value - best_value) <= 1e-12:
            best.append(field)
    return best


def get_best_action(board, model, turn):
    """
    Return the best field (1-9) for player TURN ('X' or 'O') in state BOARD
    according to the learnt MODEL: the move leading to the highest value for X,
    the lowest value for O. Ties are broken randomly.
    """
    return random.choice(_greedy_moves(board, model, turn))


# ---------------------------------------------------------------------------
# learning
# ---------------------------------------------------------------------------

def td_update(model, state, next_state, step_size):
    """V[s] <- V[s] + step_size * (V[s'] - V[s])"""
    v = get_value(model, state)
    model[state] = v + step_size * (get_value(model, next_state) - v)


def make_move_and_learn(board, model, turn, exploration_rate, step_size):
    """
    Make one move for player TURN and learn from it:
      - with probability (1 - exploration_rate) choose greedily (best move for
        X / worst-for-X move for O), otherwise choose a random move;
      - execute the move (board s -> s');
      - after a greedy move apply the TD update V[s] += a * (V[s'] - V[s]).
        (As in Sutton & Barto, exploratory moves do not cause an update,
        because they do not reflect what the player would really do.)
    Returns (new_board, was_exploratory).
    """
    if random.random() < exploration_rate:
        field = random.choice(possible_moves(board))
        exploratory = True
    else:
        field = get_best_action(board, model, turn)
        exploratory = False

    new_board = engine.make_move(board, field, turn)
    if not exploratory:
        td_update(model, board, new_board, step_size)
    return new_board, exploratory


def learn_from_final_move(history, model, step_size):
    """
    Learn from the end of a game. HISTORY is the list of all boards of the
    game, from the initial board to the final (terminal) board.

    The last move was made by the winner (or completed a draw). The state in
    which the opponent had to move just before (history[-2]) is updated towards
    the terminal value - regardless of whether that final move was exploratory -
    so the losing player learns that this position is lost. Then the state
    before the loser's own last move (history[-3]) is backed up as well, so the
    loser learns that its last move led into that lost position.
    """
    final = history[-1]
    get_value(model, final)  # terminal value is fixed (1 / 0.5 / 0)
    if len(history) >= 2:
        td_update(model, history[-2], final, step_size)
    if len(history) >= 3:
        td_update(model, history[-3], history[-2], step_size)


def play_training_game(model, exploration_rate, step_size):
    """
    Play one self-play game (X and O both use and update MODEL).
    Returns the reward from X's perspective (+1 / 0 / -1).
    """
    board = engine.get_initial_board()
    history = [board]
    while True:
        turn = engine.whos_turn(board)
        board, _ = make_move_and_learn(board, model, turn,
                                       exploration_rate, step_size)
        history.append(board)
        game_over, _, reward = engine.evaluate(board)
        if game_over:
            learn_from_final_move(history, model, step_size)
            return reward
