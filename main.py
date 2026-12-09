
# project 3


import random
import math
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import time
import os
from grid_generator import setup_grid
import csv
import json
import matplotlib

from temp import EGO_RADIUS, FEATURE_NAMES
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import project2 as p2

NUM_TRIALS_B = 50   # trials per alpha

grid = setup_grid(GRID_SIZE)
possible_cells = set()
impossible_cells = set()

def open_positions():
    return [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
            if grid[r][c] != '*']

def initial_probabilities():
    cells = open_positions()
    return {cell: 1 / len(cells) for cell in cells}


cells_to_probs = initial_probabilities()

_distance_cache = {}



# Name: Raj Patel
# netid: rap378

# Name: Yug Patel 
# netid: yp517


GRID_SIZE = 30

A = 0.2
p2.A = A
p2.GRID_SIZE = GRID_SIZE

SHIPS_NUMBER = 100

RADIUS = 15
MAX_MOVES = 1500

STATES = 150
ROLLOUTS = 40


SEED = 440
REGENERATE = False

BOT_NAMES = ['Baseline B', 'Our B']
COLORS = {'Baseline B': '#257de0', 'Our B': '#f47230', 'other': '#8a8a8a', 'extra': '#00b894'}


# Create a new folder inside the current project folder
OUTPUT_FOLDER = "Results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

DATA_FILE = os.path.join(OUTPUT_FOLDER, 'episodes.npz')


RADIAL_EDGES = [0, 2, 4, 7, 11, 16, 22, 30, 40, 100000]

FEATURE_NAMES = ['entropy', 'max_prob', 'mass in top 10', 'prob at bot cell', 'expected walk dist', 'std of walk dist', 'walk dist to most likely cell', ' expected straight-line dist', 'spread of belief', 'dist to belief center',     'open neighbours of bot',
    'open cells in ship',
    'bot avg walk dist to all cells',
] + [f'mass at walk dist {RADIAL_EDGES[i]}-{RADIAL_EDGES[i + 1] - 1}' for i in range(len(RADIAL_EDGES) - 2)] \
  + [f'mass at walk dist {RADIAL_EDGES[-2]}+']

results_lines = []


def app_report(text = ''):
    results_lines.append(text) 

def ship_details(blocked):
    
    cells = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):

            if not blocked[r][c]:
                cells.append((r, c))

    index = {}
    for i, cell in enumerate(cells):
        index[cell] = i

    n = len(cells)

    c = np.array(cells, dtype = float)
    diff = c[:, None, :] - c[None, :, :]
    euclid = np.sqrt((diff ** 2).sum(axis = 2))
    ping = np.exp(-A * (euclid - 1))

    neighnours = []
    n_array = np.full((n, 4), n)

    for i, (r, c) in enumerate(cells):
        temp = [(r - 1, c), (r, c - 1), (r, c + 1), (r + 1, c)]
        lst = [index[t] for t in temp if t in index]
        neighnours.append(lst)
        n_array[i, :len(lst)] = lst

    walk = np.full((n, n), -1, dtype = np.int32)
    r = np.eye(n, dtype = bool)

    walk[r] = 0
    f = r.copy()
    step = 0

    while f.any():
        step += 1
        padded = np.hstack([f, np.zeros((n, 1), dtype=bool)])
        # Get the first set of neighboring positions
        n1 = padded[:, n_array[:, 0]]
        n2 = padded[:, n_array[:, 1]]
        n3 = padded[:, n_array[:, 2]]
        n4 = padded[:, n_array[:, 3]]

        n = n1 | n2 | n3 | n4
        n = n & ~r
        r = r | n

        walk[n] = step
        f = n
    if (walk < 0 ).any():
        raise ValueError("Ship is not connected")



    details = {
        'blocked': np.array(blocked, dtype=bool),
        'cells': cells,
        'index': index,
        'n': n, 
        'c': c, 
        'rows': c[:, 0].astype(int),
        'cols': c[:, 1].astype(int),
        'flat': (c[:, 0] * GRID_SIZE + c[:, 1]).astype(int),
        'euclid': euclid,
        'ping': ping, 
        'neighnours': neighnours,
        'walk': walk, 
        'radial_bin': (np.digitize(walk, RADIAL_EDGES) - 1).astype(np.int8),
        'centrality': walk.mean(axis=1),
    }

    return details

# features of states (ship, belief, bot position)

def state_featuers(info, belief, index):
    walk = info['walk'][index]
    c = info['c']

    entropy = -np.sum(belief[belief > 0] * np.log(belief[belief > 0]))
    
    top_10 = np.partition(belief, -10)[-10:].sum()
    exp_walk = belief @ walk
    std_walk = math.sqrt(max(belief @ (walk - exp_walk)**2, 0))
    center = belief @ c
    spread = math.sqrt(belief @ ((c - center)**2).sum(axis=1))
    to_center = math.sqrt(((c[index] - center)**2).sum())
    
    radial = np.bincount(info['radial_bin'][index], weights=belief, minlength=len(RADIAL_EDGES) - 1)

    basic = [
        entropy,
        belief.max(),
        top_10,
        belief[index],
        exp_walk,
        std_walk,
        walk[np.argmax(belief)],
        belief @ info['euclid'][index],
        spread,
        to_center,
        len(info['neighnours'][index]),
        info['n'],
        info['centrality'][index],
    ]

    return np.concatenate([basic, radial])

def data_generation():
    
    random.seed(SEED)
    rand = np.random.default_rng(SEED)
    feats, ship_ids, bots, move_nums, totals, remaining, scans_so_far, global_maps, ego_maps, map_frame, map_pos, episodes, layouts, lost_cells, start_cells = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []

    t0 = time.perf_counter()

    for ship_id in range(SHIPS_NUMBER):

        start = p2.new_trial()

        lost_bot  =p2.init_lost_bot

        blocked = []

        for row in p2.ship_layout:
            new_row = []

            for cell in row:
                if (cell == '*'):
                    new_row.append(True)
                else:
                    new_row.append(False)

            blocked.append(new_row)

        blocked = np.array(blocked)
        info = ship_details(blocked)

        layouts.append(blocked)
        lost_cells.append(lost_bot)
        start_cells.append(start)

        for bot_id, strategy in enumerate([p2.run_type2, p2.run_type2_improved]):
            cost, n_scans = p2.run_strategy(strategy, start)
            history = p2.move_history
            total = p2.MOVES

            if (len(history) != total + 1):
                raise ValueError("History length does not match number of moves!")
            
            episodes.append((ship_id, bot_id, total, n_scans, cost))

            random_numbers = rand.random(len(history))
            keep_condition = random_numbers < 0.1
            keep_indices = np.flatnonzero(keep_condition)
            keep_list = keep_indices.tolist()
        
            keep = set(keep_list)

            if (bot_id == 1):
                extra = 2
            else:
                extra = 0

            for move_number, step in enumerate(history):

                probs = step['probabilities']
                b = np.array([probs[cell] for cell in info['cells']])
                i = info['index'][step['position']]

                if move_number in keep:
                    map_frame.append(len(feats))

                    m = np.zeros(GRID_SIZE* GRID_SIZE, dtype = np.float32)
                    m[info['flat']] = b

                    global_maps.append(m)

                    size = 2 * EGO_RADIUS + 1
                    ego = np.zeros((size, size), dtype = np.float32)

                    row_offsets = info['rows'] - info['rows'][i]
                    col_offsets = info['cols'] - info['cols'][i]

                    within_radius = (
                        (np.abs(row_offsets) <= EGO_RADIUS) &
                        (np.abs(col_offsets) <= EGO_RADIUS)
                    )

                    ego[
                        row_offsets[within_radius] + EGO_RADIUS,
                        col_offsets[within_radius] + EGO_RADIUS
                    ] = b[within_radius]

                    flattened_grid = ego.ravel()

                    ego_maps.append(flattened_grid)
                    map_pos.append(step['position'])
                    
def scan_update(info, b, pos, ping):
    if ping:
        likelihood = info['ping'][pos]
    else:
        likelihood = 1 - info['ping'][pos]
    
    new_b = b * likelihood
    new_b[pos] = 0

    return new_b / new_b.sum()

def detector(info, pos, lost, rng):

    random_number = rng.random()
    probability = info['ping'][pos, lost]

    if random_number < probability:
        return True
    else:
        return False

def b_choice(info, b, pos, rng):
    walk = info['walk'][pos]
    weighted = b / (walk + 0.5)
    best = np.flatnonzero(weighted == weighted.max())

    nearest = best[walk[best] == walk[best].min()]
    target = int(nearest[rng.randrange(len(nearest))])

    return min(info['neighnours'][pos], key=lambda n: info['walk'][n, target])

def b_start_belief(info, start, lost, rng):

    b = np.full(info['n'], 1 / info['n'])

    if(start != lost):
        for r in range(2):
            b = scan_update(info, b, start, detector(info, start, lost, rng))
    return b

def simulate_our_b(info, b, pos, lost, rng, num_ships = 200, already_scanned=False, first_move=None, policy=None):
    p2_moves = []
    fast_moves = []


    random.seed(SEED + 7)
    rng = random.Random(SEED + 8)

    for r in range(num_ships):
        start = p2.new_trial() 
        lost = p2.init_lost_bot

        p2.run_strategy(p2.run_type2_improved, start)
        p2_moves.append(p2.MOVES)

        info = ship_details(
            np.array([[cell == '*' for cell in row]
                      for row in p2.ship_layout])
        )

        s, l = info['index'][start], info['index'][lost]
        b0 = b_start_belief(info, s, l, rng)

        b = b0.copy()
        pos = s
        moves = 0

        while pos != l and moves < MAX_MOVES:

            if not (already_scanned and moves == 0):
                b = scan_update(info, b, pos,
                                detector(info, pos, l, rng))

            if(moves == 0) and first_move is not None:
                nxt = first_move

            elif policy is not None:
                nxt = policy(info, b, pos, rng)

            else:
                nxt = b_choice(info, b, pos, rng)

            pos = nxt
            moves += 1
        fast_moves.append(moves)

    m1, e1 = mean_and_error(p2_moves)
    m2, e2 = mean_and_error(fast_moves)

    app_report(
        f'Simulator check ({num_ships} ships): '
        f'project 2 Our B {m1:.1f} ± {e1:.1f} moves, '
        f'fast numpy Our B {m2:.1f} ± {e2:.1f} moves'
    )
    
def mean_and_erros(values):
    values = list(values)

    mean = sum(values) / len(values)
    total = 0

    for v in values: 

        difference = v - mean
        squared_difference = difference ** 2
        total += squared_difference

    var = total / (len(v) - 1)

    return mean, 1.96 * math.sqrt(var / len(values))

def bootstrap_by_ship(values, ship_array, n_boot = 2000, seed = 0):

    ships, inverse = np.unique(ship_array, return_inverse = True)
    sums = np.bincount(inverse, weights = values)


    counts = np.bincount(inverse).astype(float) 
    rng = np.random.default_rng(seed)

    pick = rng.integers(0, len(ships), size = (n_boot, len(ships)))
    boot = sums[pick].sum(axis = 1 ) / counts[pick].sum(axis = 1)

    return values.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

def standardize_fit(x):

    mean = x.mean(axis = 0)
    std = x.std(axis = 0)

    std[std < 1e-12] = 1

    return mean, std


def pca_fit(x, k):
    mean = x.mean(axis = 0)
    xc = x - mean

    cov = xc.T @ xc / (len(x) - 1)

    eigvals, eigvecs = np.linalg.eigh(cov)

    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0, None)
    eigvecs = eigvecs[:, order]

    return {'mean': mean, 'components': eigvecs[:, :k], 'explained': eigvals / eigvals.sum()}

def pca_transform(pca, X):
    return (X - pca['mean']) @ pca['components']

def train_logistic(x, y, lr = 0.5, iterations = 1500, l2 = 1e-4):
    n, d = x.shape
    w = np.zeros(d)

    b = 0.0

    for r in range(iterations):

        p = 1 / (1 + np.exp(-np.clip((x @ w + b), -50, 50)))
        grad_w = x.T @ (p - y) / n + l2 * w

        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

def logistic_logits(model, x):
    w, b = model
    return x @ w + b

def train_ridge(x, y, lam):
    x1 = np.hstack([x, np.ones((len(x), 1))])

    penalty = lam * np.eye(x1.shape[1])

    penalty[-1, -1] = 0
    return np.linalg.solve(x1.t @ x1 + penalty, x1.t @ y)

def mlp_forward(params, x):
    acts = [x]
    h = x

    for k, (w, b) in enumerate(params):
        z = h @ w + b
        if(k < len(params) - 1):
            h = np.maximum(z, 0)
        else:
            h = z

        acts.append(h)

    return h[:, 0], acts

def mlp_backward(params, acts, grad_out):
    grads = [None] * len(params)
    
    g = grad_out[:, None]
    indices = range(len(params))
    reversed_indices = reversed(indices)

    for k in reversed_indices:
        w, temp = params[k]
        grads[k] = [acts[k].t @ g, g.sum(axis = 0)]
        
        if(k > 0):
            g = (g @ w.t) * (acts[k] > 0) 
    return grads

def mlp_loss(out, y, task):
    if(task == 'regression'):
        return np.mean((out - y) ** 2)
    return np.mean(np.logaddexp(0, out) - y * out)

def mlp_loss_gradient(out, y, task):
    if(task == 'regression'):
        return 2 * (out - y) / len(y)
    return ((1 / (1 + np.exp(-np.clip(out, -50, 50)))) - y) / len(y)

def init_mlp(layer_sizes, rng):
    params = []

    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        w = rng.normal(0, math.sqrt(2 / n_in), size = (n_in, n_out))
        params.append([w, np.zeros(n_out)])
    return params

def check_gradients():

    rng = np.random.default_rng(0)
    x = rng.normal(size = (6, 4))
    worst = 0

    for task, y in [('regression', rng.normal(size = 6)), ('classification', (rng.random(6) > 0.5).astype(float))]:
        params = init_mlp([4, 5, 3, 1], rng)
        out, acts = mlp_forward(params, x)
        grads = mlp_backward(params, acts, mlp_loss_gradient(out, y, task))

        eps = 1e-6

        for k in range(len(params)):
            for j in range(2):
                t = np.nditer(params[k][j], flags = ['multi_index'])
                for r in t:
                    idx = t.multi_index
                    old = params[k][j][idx]

                    params[k][j][idx] = old + eps
                    up = mlp_loss(mlp_forward(params, x)[0], y, task)

                    params[k][j][idx] = old - eps
                    down = mlp_loss(mlp_forward(params, X)[0], y, task)


                    params[k][j][idx] = old
                    numeric = (up - down) / (2 * eps)

                    analytic = grads[k][j][idx]
                    worst = max(worst, abs(numeric - analytic) / max(abs(numeric) + abs(analytic), 1e-8))


    app_report(f'Gradient check of our neural net backprop: worst relative error = {worst:.2e}')

def train_mlp(x_train, y_train, x_val, y_val, task, hidden = (64, 64), epochs = 60, lr = 1e-3, batch_size = 256, l2 = 1e-4, patience = 8, seed = 0):
    
    rng = np.random.default.rng(seed)
    params = init_mlp([x_train.shape[1], *hidden, 1], rng)
    m = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]
    v = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]

    beta1, beta2, t = 0.9, 0.999, 0

    history = {'train': [], 'val': []}
    best_val, best_params, bad = float('inf'), None, 0

    n = len(x_train)
    check = rng.choice(n, size = min(n, 20000), replace = False)

    for e in range(epochs):
        order = rng.permutation(n)

        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            out, acts = mlp_forward(params, x_train[idx])
            grads = mlp_backward(params, acts, mlp_loss_gradient(out, y_train[idx], task))
            t += 1

            for k in range(len(params)):
                for j in range(2):
                    g = grads[k][j]
                    if(j == 0):
                        g = g + (l2 * params[k][j])

                        m[k][j] = beta1 * m[k][j] + (1 - beta1) * g
                        v[k][j] = beta2 * v[k][j] + (1 - beta2) * g**2
                        m_hat = m[k][j] / (1 - beta1**t)
                        v_hat = v[k][j] / (1 - beta2**t)
                        params[k][j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    
        train_loss = mlp_loss(mlp_forward(params, x_train[check])[0], y_train[check], task)
        val_loss = mlp_loss(mlp_forward(params, x_val)[0], y_val, task)
        history['train'].append(train_loss)
        history['val'].append(val_loss)

        if(val_loss < best_val - 1e-6):
            best_val = val_loss
            best_params = []

            for w, b in params:
                copied_w = w.copy()
                copied_b = b.copy()

                best_params.append([copied_w, copied_b])
        else:
            bad += 1
            if bad >= patience:
                break
        
    return best_params, history


def plot_bars_with_ci(labels, means, lows, highs, colors, ylabel, title, filename, hline = None, hline_label = None):
    
    plt.figure(figsize = (9, 5.5))
    x = np.arange(len(labels))

    errors = [np.array(means) - np.array(lows), np.array(highs) - np.array(means)]

    plt.bar(x, means, yerr = errors, capsize = 4, color = colors, width = 0.6)

    for i, mval in enumerate(means):
        plt.text(i, highs[i], f'{mval:.3f}' if mval < 2 else f'{mval:.1f}', ha = 'center', va = 'bottom', fontsize = 9)
    
    if hline is not None:
        plt.axhline(hline, color = 'black', linestyle = '--', linewidth = 1, label = hline_label)
        plt.legend()

    plt.xticks(x, labels, rotation=15)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis = 'y', alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, filename), dpi = 200)
    plt.close()

def balanced(mask, labels, seed):
    r = np.random.default_rng(seed)
    idx0 = np.flatnonzero(mask & (labels == 0))
    idx1 = np.flatnonzero(mask & (labels == 1))
    k = min(len(idx0), len(idx1))
    return np.concatenate([r.choice(idx0, k, replace = False), r.choice(idx1, k, replace = False)])


def question1(data, split):
    app_report('\n================ Question 1: Baseline B vs Our B ================')
    episodes = data['episodes']

    base = episodes[episodes[:, 1] == 0]
    ours = episodes[episodes[:, 1] == 1]
    base = base[np.argsort(base[:, 0])]
    ours = ours[np.argsort(ours[:, 0])]
    base_moves, ours_moves = base[:, 2], ours[:, 2]
    diffs = base_moves - ours_moves

    rng = np.random.default_rng(SEED)
    flips = rng.choice([-1, 1], size = (10000, len(diffs)))

    p_value = np.mean(np.abs((flips * diffs).mean(axis = 1)) >= abs(diffs.mean()))

    for name, moves_, scans_, costs_ in [('Baseline B', base_moves, base[:, 3], base[:, 4]), ('Our B', ours_moves, ours[:, 3], ours[:, 4])]:

        app_report(f'{name}: moves {mean_and_erros(moves_)[0]:.1f} ± {mean_and_erros(moves_)[1]:.1f}, ' f'median {np.median(moves_):.0f}, scans {mean_and_erros(scans_)[0]:.1f}, ' f'cost {mean_and_erros(costs_)[0]:.1f} ± {mean_and_erros(costs_)[1]:.1f}')
    app_report(f'Paired difference (Baseline - Ours) in moves: {diffs.mean():.1f} ± {mean_and_erros(diffs)[1]:.1f}, ' f'sign-flip p = {p_value:.4f}')
    app_report(f'Our B shorter on {np.mean(diffs > 0) * 100:.1f}% of ships, tied {np.mean(diffs == 0) * 100:.1f}%, ' f'longer {np.mean(diffs < 0) * 100:.1f}%')

    plt.figure(figsize = (9, 5.5))
    bins = np.linspace(0, np.percentile(np.concatenate([base_moves, ours_moves]), 99), 40)

    for name, moves_ in [('Baseline B', base_moves), ('Our B', ours_moves)]:
        plt.hist(moves_, bins = bins, histtype='step', linewidth = 2, color = COLORS[name], label = f'{name} (mean {moves_.mean():.1f})')

    plt.xlabel('Moves to find LostBot ')
    plt.ylabel('Num of episodes')
    plt.title(f'Episode lengths, {len(base_moves)} ships, alpha = {A}')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_episode_lengths.png'), dpi = 200)
    plt.close()

    feats = data['feats'].astype(float)
    bot = data['bot']
    use = data['move'] > 0  
    app_report(f'\nFrames: {len(feats)} total, using {use.sum()} (frame 0 removed, it is trivially different)')


    d_values = []
    for j, name in enumerate(FEATURE_NAMES):

        x0 = feats[use & (bot == 0), j]
        x1 = feats[use & (bot == 1), j]
        pooled = math.sqrt((x0.var() + x1.var()) / 2)
        if(pooled > 0):
            d = (x1.mean() - x0.mean()) / pooled
        else:
            d = 0

        d_values.append(d)

    app_report('Feature differences (Cohen\'s d = (Our B - Baseline B) / pooled std):')
    
    for j in np.argsort(-np.abs(d_values)):

        x0 = feats[use & (bot == 0), j]
        x1 = feats[use & (bot == 1), j]
        app_report(f' {FEATURE_NAMES[j]:<34} Baseline {x0.mean():9.4f}  Ours {x1.mean():9.4f}   d = {d_values[j]:+.3f}')

    order = np.argsort(d_values)
    plt.figure(figsize = (9, 7))

    y_positions = np.arange(len(order))

    ordered_values = np.array(d_values)[order]
    bar_colors = []

    for j in order:
        if(d_values[j] > 0):
            color = COLORS['Our B']
        else:
            color = COLORS['Baseline B']
        bar_colors.append(color)

    plt.barh(
        y_positions,
        ordered_values,
        color=bar_colors
    )

    y_positions = np.arange(len(order))

    ordered_feature_names = []

    for j in order:

        feature_name = FEATURE_NAMES[j]

        ordered_feature_names.append(feature_name)

    plt.yticks(
        y_positions,
        ordered_feature_names,
        fontsize=8
    )
    plt.axvline(0, color='black', linewidth = 0.8)

    for x_ in (-0.2, 0.2):
        plt.axvline(x_, color='gray', linewidth = 0.8, linestyle = ':')
        

    plt.xlabel("Cohen's d  (> 0: larger for Our B,  < 0: larger for Baseline B,  dotted = 'small' effect)")
    plt.title('How each state feature differs between the two bots')
    plt.grid(axis = 'x', alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_feature_differences.png'), dpi=200)
    plt.close()


    map_rows = data['map_frame']
    map_use = data['move'][map_rows] > 0
    map_rows = map_rows[map_use]
    map_bot = bot[map_rows]
    map_ship = data['ship'][map_rows]
    g = data['global_maps'][map_use].astype(float)
    e = data['ego_maps'][map_use].astype(float)


    tr_m = np.isin(map_ship, split['train'])
    te_m = np.isin(map_ship, split['test'])
    va_m = np.isin(map_ship, split['val'])


    pca_g = pca_fit(g[tr_m], 50)
    pca_e = pca_fit(e[tr_m], 50)
    np.isin(map_ship, split['train'])
    mean_f, std_f = standardize_fit(feats[use & np.isin(data['ship'], split['train'])])
    pca_f = pca_fit((feats[map_rows] - mean_f) / std_f, 2)

    app_report(f'\n PCA on {tr_m.sum()} training maps: first 2 components explain '
        f'{pca_g["explained"][:2].sum() * 100:.1f}% (global map, 900 dims), '
        f'{pca_e["explained"][:2].sum() * 100:.1f}% (egocentric map, {E.shape[1]} dims); '
        f'50 components explain {pca_g["explained"][:50].sum() * 100:.1f}% / {pca_e["explained"][:50].sum() * 100:.1f}%')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    plot_rng = np.random.default_rng(1)
    show = plot_rng.choice(np.flatnonzero(te_m), size = min(2500, te_m.sum()), replace = False)


    for ax, (title, Z) in zip(axes, [('Global 30x30 belief map', pca_transform(pca_g, g)[:, :2]), ('Egocentric belief map (bot at center)', pca_transform(pca_e, e)[:, :2]), ('Hand-made features', pca_transform(pca_f, (feats[map_rows] - mean_f) / std_f))]):
        for bot_id in (0, 1):
            pick = show[map_bot[show] == bot_id]
            ax.scatter(Z[pick, 0], Z[pick, 1], s = 6, alpha = 0.4, color = COLORS[BOT_NAMES[bot_id]], label = BOT_NAMES[bot_id], edgecolors = 'none')
        
        ax.set_title(title)
        ax.set_xlabel('PC 1')
        ax.set_ylabel('PC 2')
        ax.grid(alpha = 0.3)
        ax.legend(markerscale = 3)
    plt.suptitle('Test states projected onto the first 2 principal components')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_pca_scatter.png'), dpi = 200)
    plt.close()

    plt.figure(figsize=(9, 5.5))

    for name, pca_, color in [('Global map', pca_g, COLORS['other']), ('Egocentric map', pca_e, COLORS['extra'])]: 
        plt.plot(np.arange(1, 51), np.cumsum(pca_['explained'][:50]), marker = 'o', markersize = 3, linewidth = 2, label = name, color = color)


    plt.xlabel('Number of principal components')
    plt.ylabel('Fraction of variance explained')
    plt.title('PCA: how many directions do the belief maps really use?')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_pca_explained_variance.png'), dpi = 200)
    plt.close()

    size = 2 * EGO_RADIUS + 1

    mean_ego = []

    for k in (0, 1):
        selected_e = e[map_bot == k]

        mean_values = selected_e.mean(axis=0)

        mean_matrix = mean_values.reshape(size, size)
        mean_ego.append(mean_matrix)

    fig, axes = plt.subplots(1, 3, figsize = (16, 5))

    v_max = max(mean_ego[0].max(), mean_ego[1].max())

    for a_x, k in zip(axes[:2], (0, 1)):
        im = a_x.imshow(mean_ego[k], cmap = 'Blues', vmin = 0, v_max = v_max, extent = [-EGO_RADIUS - 0.5, EGO_RADIUS + 0.5, EGO_RADIUS + 0.5, -EGO_RADIUS - 0.5])
        a_x.set_title(f'{BOT_NAMES[k]}: average belief around the bot')
        a_x.set_xlabel('column offset from bot')
        a_x.set_ylabel('row offset from bot')
        plt.colorbar(im, a_x = a_x, fraction = 0.046)
    
    diff_map = mean_ego[1] - mean_ego[0]
    limit = np.abs(diff_map).max()

    im = axes[2].imshow(diff_map, cmap = 'RdBu_r', vmin =- limit, v_max = limit, extent = [-EGO_RADIUS - 0.5, EGO_RADIUS + 0.5, EGO_RADIUS + 0.5, -EGO_RADIUS - 0.5])
    axes[2].set_title('Our B minus Baseline B (red = more for Our B)')
    axes[2].set_xlabel('column offset from bot')
    plt.colorbar(im, a_x = axes[2], fraction = 0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_average_egocentric_maps.png'), dpi = 200)
    plt.close()

    near = (np.abs(np.arange(size) - EGO_RADIUS)[:, None] <= 3) & (np.abs(np.arange(size) - EGO_RADIUS)[None, :] <= 3)

    is_near = (np.abs(np.arange(size) - EGO_RADIUS)[:, None] <= 3) & (np.abs(np.arange(size) - EGO_RADIUS)[None, :] <= 3)

    app_report(f'Average belief inside the 7x7 window around the bot: Baseline B {mean_ego[0][is_near].sum():.3f}, ' f'Our B {mean_ego[1][is_near].sum():.3f}')

    ship = data['ship'] 


    train1 = balanced(use & np.isin(ship, split['train']), bot, 1)
    val1 = balanced(use & np.isin(ship, split['val']), bot, 2)
    test1 = balanced(use & np.isin(ship, split['test']), bot, 3)

    xf = (feats - mean_f) / std_f
    y = bot.astype(float)

    results = []

    def evaluate(name, logits, rows, ship_ids, labels):
        
        is_correct = ((logits > 0) == (labels > 0.5)).astype(float)
        acc, lo, hi = bootstrap_by_ship(is_correct, ship_ids)
        results.append((name, acc, lo, hi))
        app_report(f'  {name:<42} test accuracy {acc * 100:5.1f}%  (95% CI {lo * 100:.1f} - {hi * 100:.1f})')
        
        return is_correct
    
    rng = np.random.default_rng(5)

    train_labels = y[train1]
    shuffled = rng.permutation(train_labels)
    app_report(f'\nClassifiers (train {len(train1)} / val {len(val1)} / test {len(test1)} frames, balanced, split by ship):')

    model = train_logistic(xf[train1], shuffled)

    evaluate('Logistic, features, SHUFFLED labels (control)', logistic_logits(model, xf[test1]), test1, ship[test1], y[test1])

    model_lr = train_logistic(xf[train1], y[train1])
    evaluate('Logistic regression, hand-made features', logistic_logits(model_lr, xf[test1]), test1, ship[test1], y[test1])

    mlp_params, temp = train_mlp(xf[train1], y[train1], xf[val1], y[val1], 'classification', epochs = 40, seed = 1)
    
    mlp_logits_te = mlp_forward(mlp_params, xf[test1])[0]
    mlp_correct = evaluate('Neural net (64-64), hand-made features', mlp_logits_te, test1, ship[test1], y[test1])

    tr_b = balanced(tr_m, map_bot, 4)
    te_b = balanced(te_m, map_bot, 6)

    for name, pca_, M in [('Logistic regression, global map PCA-50', pca_g, g), ('Logistic regression, egocentric map PCA-50', pca_e, E)]:
        z = pca_transform(pca_, M)
        z_mean, z_std = standardize_fit(z[tr_b])

        z = (z - z_mean) / z_std
        model = train_logistic(z[tr_b], map_bot[tr_b].astype(float))
        evaluate(name, logistic_logits(model, Z[te_b]), te_b, map_ship[te_b], map_bot[te_b].astype(float))
    
    app_report('  Logistic regression weights on standardized features (+ means "looks like Our B"):')
    w = model_lr[0]

    absolute_weights = np.abs(w)
    sorted_indices = np.argsort(-absolute_weights)
    top_indices = sorted_indices[:6]

    for j in top_indices:
        app_report(f'    {FEATURE_NAMES[j]:<34} {w[j]:+.3f}')
    
    names = []

    for r in results:
        name = r[0]
        name = name.replace('Logistic regression', 'Logistic')
        name = name.replace(', ', ',\n')
        names.append(name)


    accuracies = [r[1] for r in results]
    lower_bounds = [r[2] for r in results]
    upper_bounds = [r[3] for r in results]

    colors = [COLORS['other']] + [COLORS['extra']] * (len(results) - 1)

    plot_bars_with_ci(
        names,
        accuracies,
        lower_bounds,
        upper_bounds,
        colors,
        'Test accuracy (balanced)',
        'Which bot made this state? Accuracy on test ships',
        'q1_classifier_accuracy.png',
        hline = 0.5,
        hline_label = 'random guess (50%)'
    )

    ent = feats[test1, 0]
    edges = np.quantile(ent, np.linspace(0, 1, 7))

    app_report('  Neural net balanced accuracy by entropy of the belief (low entropy = bot is almost sure):')

    bin_acc = []
    for k in range(6):
        is_in_bin = (ent >= edges[k]) & (ent <= edges[k + 1])
        labels_bin = y[test1][is_in_bin]

        weights = np.where(labels_bin == 1, 0.5 / max(labels_bin.mean(), 1e-9), 0.5 / max(1 - labels_bin.mean(), 1e-9))
        acc, lo, hi = bootstrap_by_ship(mlp_correct[is_in_bin] * weights, ship[test1][is_in_bin])
        
        bin_acc.append((acc, lo, hi))
        app_report(f'    entropy {edges[k]:.2f} - {edges[k + 1]:.2f}: {acc * 100:.1f}% 'f'(CI {lo * 100:.1f} - {hi * 100:.1f}), {labels_bin.mean() * 100:.0f}% of these frames are Our B')

    plt.figure(figsize=(9, 5.5))
    centers = (edges[:-1] + edges[1:]) / 2
    accs = np.array(bin_acc)

    plt.errorbar(centers, accs[:, 0], yerr = [accs[:, 0] - accs[:, 1], accs[:, 2] - accs[:, 0]], marker = 'o', capsize = 3, color = COLORS['extra'], linewidth = 2, label = 'Neural net, hand-made features')    

    plt.axhline(0.5, color = 'black', linestyle = '--', linewidth = 1, label = 'random guess')
    plt.xlabel('Entropy of the belief (nats)  - high = early in the search, low = almost sure')
    plt.ylabel('Balanced test accuracy')
    plt.title('Telling the bots apart at different stages of the search')
    plt.legend()
    plt.grid(alpha = 0.3)


    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_accuracy_vs_stage.png'), dpi = 200)
    plt.close()


    test_ep = use & np.isin(ship, split['test'])

    logits_all = mlp_forward(mlp_params, xf[test_ep])[0]
    keys = ship[test_ep] * 2 + bot[test_ep]

    uniq, inv = np.unique(keys, return_inverse = True)
    ep_logit = np.bincount(inv, weights=logits_all) / np.bincount(inv)
    ep_label = uniq % 2
    ep_acc = np.mean((ep_logit > 0) == (ep_label == 1))
    app_report(f'  Whole-episode accuracy (average of the frame logits, {len(uniq)} test episodes): {ep_acc * 100:.1f}%')
    app_report(f'  For comparison, "the longer episode of the pair is Baseline B": ' f'{(np.mean(diffs > 0) + 0.5 * np.mean(diffs == 0)) * 100:.1f}%')


def question_2(data, split):
    app_report('\nQuestion 2: predicting moves remaining for Our B')

    ours = data['bot'] == 1
    feats = data['feats'].astype(float)
    ship = data['ship']
    y_all = data['remaining'].astype(float)

    


















def get_path_distances(start):
    if start not in _distance_cache:
        distances = {start: 0}
        queue = deque([start])

        while queue:
            r, c = queue.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c),
                           (r, c - 1), (r, c + 1)):
                if (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE
                        and grid[nr][nc] != '*'
                        and (nr, nc) not in distances):
                    distances[(nr, nc)] = distances[(r, c)] + 1
                    queue.append((nr, nc))
        _distance_cache[start] = distances

    return _distance_cache[start]


# given two cells this function finds the distance 
def distance_between_cells(cell1, cell2):

    return get_path_distances(cell1).get(cell2, float('inf'))


# given two cells this function finds the euclidean distance 
def euclidean_distance(cell1, cell2):
    r1, c1 = cell1
    r2, c2 = cell2

    return math.sqrt((r2 - r1)**2 + (c2 - c1)**2)


def type2_detector(curr_locator_bot):
    global TOTAL_COST, SCANS
    TOTAL_COST += COST * 0.5
    SCANS += 1
    dist = euclidean_distance(curr_locator_bot, init_lost_bot)
    ping_prob = math.exp(-A * (dist - 1))

    if random.random() < ping_prob:

        return 'PING'
    return 'NO PING'

# find the edges of the radius for type 1
def find_edges(cell):
    r, c = cell
    temp = []

    distances = [1, max(1, K // 2), max(1, K - 1)]

    for d in distances:
        directions = [
            (0, -d),  # left
            (0, d),   # right
            (-d, 0),  # up
            (d, 0)    # down
        ]

        for dr, dc in directions:
            new_r = r + dr
            new_c = c + dc

            if (0 <= new_r < GRID_SIZE and 0 <= new_c < GRID_SIZE) and (grid[new_r][new_c] != '*'):
                temp.append((new_r, new_c))

    return temp

# for type2 counting  prob. for cells
def count_probability(curr_cell, result):

    for cell in cells_to_probs:
        if (cell == curr_cell):
            cells_to_probs[cell] = 0
            continue
        dis = euclidean_distance(cell, curr_cell)
        ping_prob = math.exp((0 - A)*(dis - 1))
        if (result == "PING"):
            likelihood = ping_prob
        else:
            likelihood = 1 - ping_prob

        cells_to_probs[cell] *= likelihood
        
    total = sum(cells_to_probs.values())

    for cell in cells_to_probs:
        cells_to_probs[cell] = cells_to_probs[cell]/total
    
# find the nearset cell from the given list in case probability matched for type 2
def nearest_cell(cell, cells):
    min_dis = min(
        distance_between_cells(cell, c)
        for c in cells
    )
    nearest_cells = [
        c for c in cells
        if distance_between_cells(cell, c) == min_dis
    ]
    return random.choice(nearest_cells)

# calculated scores using 

def calculate_score(curr_cell, candidate, possible_cells):

    inside = 0
    for cell in possible_cells:
        r1, c1 = candidate
        r2, c2 = cell
        if (abs(r1 - r2) <= K ) and (abs(c1 - c2) <= K):
            inside += 1

    total = len(possible_cells)
    outside = total - inside

    if(total == 0):
        return 0

    if candidate in possible_cells:
        expected_eliminated = total - (
            (inside - 1) ** 2 + outside**2
        ) / total
    else:
        expected_eliminated = (2 * inside * outside) / total
    dist = distance_between_cells(curr_cell, candidate)
    if math.isinf(dist):
        return float('-inf')
    score = expected_eliminated / (dist + 0.5)

    return score

def update_possible(possible_cells, ping):
    if (ping[0] == 1):
        
        return possible_cells & set(ping[1])
   
    impossible_cells.update(ping[1])
    return possible_cells - set(ping[1])

def next_move(cell1, cell2): # gievn current position and position of losted bot, give the best possible next cell
    r1, c1 = cell1
    neighbours = []
    temp = [(r1 - 1, c1), (r1, c1 - 1), (r1, c1 + 1), (r1 + 1, c1)]


    for c in temp:
        r3, c3 = c
        if(0 <= r3 < GRID_SIZE) and (0 <= c3 < GRID_SIZE) and ((r3, c3) != '*'):
            neighbours.append((r3, c3))

    closest_cell = min(
        neighbours,
        key=lambda cell: abs(cell[0] - cell2[0]) + abs(cell[1] - cell2[1]) + abs(cell[0] - cell2[0]) + abs(cell[1] - cell2[1]),
        default=None
    )
    
    return closest_cell


def run_type2(init_locator_bot):
    global TOTAL_COST, SCANS, MOVES

    move_history.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})
    move_history2.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})


    while init_locator_bot != init_lost_bot:

        result = type2_detector(init_locator_bot)
        count_probability(init_locator_bot, result)

        best_prob = max(cells_to_probs.values()) # the max probability

        best_cells = [] # cells having best probability
        for cell in cells_to_probs:
            if(cells_to_probs[cell] == best_prob):
                best_cells.append(cell)
        best_cell = nearest_cell(init_locator_bot, best_cells) # pick the closest one

        next_best_cell = next_move(init_locator_bot, best_cell)

        # dist = distance_between_cells(init_locator_bot, best_cell)

        TOTAL_COST += COST * 1

        MOVES += 1

        init_locator_bot = next_best_cell
        move_history.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})
        move_history2.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})


    
    # the final scan on LostBot's cell that says "found"
    TOTAL_COST += COST * 0.5
    SCANS += 1

    return TOTAL_COST


# question 6 (movement is free): scan from the cell that is expected to rule out
# the most possible cells, wherever it is on the ship

# instead of traveling to the cell with high prob, travel to the one which is near and run the detector more than one time in the start so that we can have 
#  better estimate in the start. ONce we have more data we can travel more, and we can do less detector operation 

def run_type2_improved(init_locator_bot):
    global TOTAL_COST, SCANS, MOVES

    if(init_locator_bot != init_lost_bot):
        # initially do two additional readings
        for i in range(2):
            result = type2_detector(init_locator_bot)
            count_probability(init_locator_bot, result)
    
    move_history.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})
    move_history2.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})

    while init_locator_bot != init_lost_bot:

        result = type2_detector(init_locator_bot)
        count_probability(init_locator_bot, result)

        weighted_prob = {}
        for cell in cells_to_probs:
            dis = distance_between_cells(init_locator_bot, cell)
            weighted_prob[cell] = cells_to_probs[cell] / (dis + 0.5)

        best_prob = max(weighted_prob.values()) # the max weighted probability

        best_cells = [] # cells having best weighted probability
        for cell in weighted_prob:
            if(weighted_prob[cell] == best_prob):
                best_cells.append(cell)
        best_cell = nearest_cell(init_locator_bot, best_cells) # pick the closest one

        next_best_cell = next_move(init_locator_bot, best_cell)
        # dist = distance_between_cells(init_locator_bot, best_cell)
        TOTAL_COST += COST * 1
        MOVES += 1

        init_locator_bot = next_best_cell
        move_history.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})
        move_history2.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})
    
    # the final scan on LostBot's cell that says "found"
    SCANS += 1
    TOTAL_COST += COST * 0.5

    return TOTAL_COST

def entropy_rows(weights):
    # for each row: normalise it into probabilities and return its entropy, plus the row total
    totals = weights.sum(axis=1)
    safe = np.where(weights > 0, weights, 1)
    plogp = np.where(weights > 0, weights * np.log(safe), 0).sum(axis=1)
    safe_totals = np.where(totals > 0, totals, 1)
    entropy = np.where(totals > 0, np.log(safe_totals) - plogp / safe_totals, 0)
    return entropy, totals

# intial grid with all open cells
#  experiments 
# make a new ship and place LocatorBot and LostBot on two different random open cells
def new_trial():
    global grid, init_lost_bot, ship_layout

    grid = setup_grid(GRID_SIZE)
    ship_layout = [row[:] for row in grid]
    _distance_cache.clear()

    init_locator_bot, init_lost_bot = random.sample(open_positions(), 2)
    grid[init_locator_bot[0]][init_locator_bot[1]] = 'b'
    grid[init_lost_bot[0]][init_lost_bot[1]] = 'l'
    return init_locator_bot

# reset everything one run needs, run the strategy, and return (total cost, number of scans)
def run_strategy(strategy, init_locator_bot):

    global TOTAL_COST, SCANS, MOVES
    global cells_to_probs, impossible_cells
    global move_history, move_history2

    MOVES = 0
    TOTAL_COST = 0
    SCANS = 0

    move_history = []
    move_history2 = []

    cells_to_probs = initial_probabilities()
    impossible_cells = set()

    strategy(init_locator_bot)

    return TOTAL_COST, SCANS

# average and 95% error bar of a list of numbers
def mean_and_error(values):
    mean = sum(values) / len(values)
    var = sum((v - mean)**2 for v in values) / (len(values) - 1)
    return mean, 1.96 * math.sqrt(var / len(values))

def plot_lines(x_values, series, xlabel, ylabel, title, filename, log_x=False):
    plt.figure(figsize=(9, 5.5))
    for (label, values), marker in zip(series.items(), ['o', 's', '^']):
        means = [mean_and_error(v)[0] for v in values]
        errors = [mean_and_error(v)[1] for v in values]
        plt.errorbar(x_values, means, yerr=errors, marker=marker, capsize=3, label=label)
    if log_x:
        plt.xscale('log')
    plt.xticks(x_values, [str(x) for x in x_values], rotation=45)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, filename), dpi=200)

    plt.close()

def plot_bars(labels, values, ylabel, title, filename):

    plt.figure(figsize=(9, 5.5))
    means = [mean_and_error(v)[0] for v in values]
    errors = [mean_and_error(v)[1] for v in values]
    plt.bar(labels, means, yerr=errors, capsize=4)
    for i, m in enumerate(means):
        plt.text(i + 0.25, m, f'{m:.1f}', ha='center', va='bottom')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, filename), dpi=200)
    plt.close()

def plot_movement(history, lost_bot, grid, title):

    positions = [step['position'] for step in history]

    plt.figure(figsize=(8, 8))

    # Draw obstacles
    obstacle_rows = []
    obstacle_cols = []

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if grid[r][c] == '*':
                obstacle_rows.append(r)
                obstacle_cols.append(c)

    plt.scatter(obstacle_cols, obstacle_rows,
                color='black', marker='s', label='Obstacles')

    # Draw movement path
    rows = [p[0] for p in positions]
    cols = [p[1] for p in positions]

    plt.plot(cols, rows, color='blue', marker='o',
             markersize=4, label='LocatorBot path')

    # Starting position
    plt.scatter(cols[0], rows[0], color='green',
                s=150, label='Start')

    # LostBot position
    plt.scatter(lost_bot[1], lost_bot[0], color='red',
                marker='*', s=250, label='LostBot')

    # Number each move
    for i, (r, c) in enumerate(positions):
        plt.text(c + 0.15, r + 0.15, str(i), fontsize=7)

    plt.xlim(-1, GRID_SIZE)
    plt.ylim(GRID_SIZE, -1)
    plt.xticks(range(GRID_SIZE))
    plt.yticks(range(GRID_SIZE))
    plt.grid(alpha=0.2)
    plt.xlabel('Column')
    plt.ylabel('Row')
    plt.title(title)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{title.replace(' ', '_')}.png"), dpi=200)
    plt.close()
    
def plot_actual_probability(history, lost_bot, title):

    probabilities = [
        step['probabilities'][lost_bot]
        for step in history
    ]

    moves = range(len(probabilities))

    plt.figure(figsize=(9, 5))

    plt.plot(moves, probabilities, marker='o',
             color='purple')

    plt.xlabel('Move number')
    plt.ylabel('Probability of actual LostBot position')
    plt.title(title)

    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{title.replace(' ', '_')}.png"), dpi=200)
    plt.close()

def plot_probability_heatmap(history, move_number, title):

    probabilities = history[move_number]['probabilities']

    probability_grid = np.zeros((GRID_SIZE, GRID_SIZE))

    for (r, c), prob in probabilities.items():
        probability_grid[r][c] = prob

    plt.figure(figsize=(9, 8))

    plt.imshow(probability_grid, cmap='hot', interpolation='nearest')

    plt.colorbar(label='Probability')

    position = history[move_number]['position']

    plt.scatter(position[1], position[0],
                color='cyan', marker='x', s=150,
                label='LocatorBot')

    plt.xlabel('Column')
    plt.ylabel('Row')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{title.replace(' ', '_')}.png"), dpi=200)
    plt.close()

def save_episode_data(episode_id, bot_type, history, total_moves):

    file_name = os.path.join(OUTPUT_FOLDER, "episode_data.csv")
    file_exists = os.path.isfile(file_name)

    with open(file_name, 'a', newline='') as f:

        writer = csv.DictWriter(f, fieldnames=[
            'Episode ID',
            'Bot type',
            'Ship layout',
            'Probability map',
            'LocatorBot position',
            'Current move',
            'Total moves in episode',
            'Remaining moves'

        ])

        if not file_exists:
            writer.writeheader()

        for move_number, step in enumerate(history):
            
            probability_grid = np.zeros((GRID_SIZE, GRID_SIZE))

            for (r, c), prob in step['probabilities'].items():
                probability_grid[r][c] = prob
                
            writer.writerow({
                "Episode ID": episode_id,
                "Bot type": bot_type,
                "Ship layout": json.dumps(ship_layout),
                "Probability map": json.dumps(probability_grid.tolist()),
                "LocatorBot position": json.dumps(step['position']),
                "Current move": move_number,
                "Total moves in episode": total_moves,
                "Remaining moves": max(0, total_moves - move_number)
            })

def find_average_moves():

    b_cost = []
    b_scans = []

    for A in A_values:
        costs = []
        scans = []

        for t in range(NUM_TRIALS_B):

            start = new_trial()

            cost, n_scans = run_strategy(run_type2_improved, start)

            costs.append(cost)
            scans.append(n_scans)

        b_cost.append(costs)
        b_scans.append(scans)

        print(f'alpha = {A}: scans Our B {mean_and_error(scans)[0]:.1f}')

if __name__ == "__main__":

    start_time = time.perf_counter()
    
    b_strategies = [('Baseline B', run_type2), ('Our B', run_type2_improved)]
    b_cost = {name: [] for name, _ in b_strategies}
    b_scans = {name: [] for name, _ in b_strategies}

    for A in A_values:
        costs = {name: [] for name, _ in b_strategies}
        scans = {name: [] for name, _ in b_strategies}

        for t in range(NUM_TRIALS_B):
            start = new_trial()
            MOVES = 0
            all_histories = {}

            for name, strategy in b_strategies:

                cost, n_scans = run_strategy(strategy, start)

                history = move_history.copy()
                all_histories[name] = history

                total_moves = MOVES

                save_episode_data(
                    episode_id=t + 1,
                    bot_type=name,
                    history=history,
                    total_moves=total_moves
                )

                costs[name].append(cost)
                scans[name].append(n_scans)

        for name, _ in b_strategies:
            b_cost[name].append(costs[name])
            b_scans[name].append(scans[name])

        print(f'alpha = {A}: '
              f'cost Baseline B {mean_and_error(costs["Baseline B"])[0]:.1f}, Our B {mean_and_error(costs["Our B"])[0]:.1f} | '
              f'scans Baseline B {mean_and_error(scans["Baseline B"])[0]:.1f}, Our B {mean_and_error(scans["Our B"])[0]:.1f}, '
              f'Free-move B {mean_and_error(scans["Free-move B"])[0]:.1f}')

    
    end_time = time.perf_counter()

    total_runtime = end_time - start_time

    print("\n----------------------------")
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"Total runtime: {total_runtime / 60:.2f} minutes")
    print("----------------------------")


    for name, history in all_histories.items():

        print(f"Plotting {name}")

        plot_movement(
            history,
            init_lost_bot,
            grid,
            name + " - Movement"
        )

        plot_actual_probability(
            history,
            init_lost_bot,
            name + " - Actual LostBot Probability"
        )

        # Show heatmaps at selected moves
        for move in [0, 5, 10, 15]:
            if move < len(history):
                plot_probability_heatmap(
                    history,
                    move,
                    name + f" - Probability at Move {move}"
                )