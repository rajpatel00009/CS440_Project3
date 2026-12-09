# raj and yug patel creation 

# they present this shitty code 


# project 3

import random
import math
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import time
import os
from grid_generator import setup_grid
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import project2 as p2

NUM_TRIALS_B = 50   # trials per alpha

# grid = setup_grid(GRID_SIZE)
# possible_cells = set()
# impossible_cells = set()

# def open_positions():
#     return [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
#             if grid[r][c] != '*']

# def initial_probabilities():
#     cells = open_positions()
#     return {cell: 1 / len(cells) for cell in cells}


# cells_to_probs = initial_probabilities()

_distance_cache = {}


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
REGENERATE = True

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

    for i, (r, col) in enumerate(cells):
        temp = [(r - 1, col), (r, col - 1), (r, col + 1), (r + 1, col)]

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

        nxt = n1 | n2 | n3 | n4
        nxt = nxt & ~r
        r = r | nxt

        walk[nxt] = step
        f = nxt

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

    spread = math.sqrt(belief @ ((c - center) ** 2).sum(axis = 1))
    to_center = math.sqrt(((c[index] - center) ** 2).sum())
    
    radial = np.bincount(info['radial_bin'][index], weights = belief, minlength = len(RADIAL_EDGES) - 1)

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

            if(len(history) != total + 1):
                raise ValueError("History length does not match number of moves!")
            
            episodes.append((ship_id, bot_id, total, n_scans, cost))

            random_numbers = rand.random(len(history))
            keep_condition = random_numbers < 0.1
            keep_indices = np.flatnonzero(keep_condition)
            keep_list = keep_indices.tolist()
        
            keep = set(keep_list)

            if(bot_id == 1):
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

                    size = 2 * RADIUS + 1
                    ego = np.zeros((size, size), dtype = np.float32)

                    row_offsets = info['rows'] - info['rows'][i]
                    col_offsets = info['cols'] - info['cols'][i]

                    within_radius = (
                        (np.abs(row_offsets) <= RADIUS) &
                        (np.abs(col_offsets) <= RADIUS)
                    )

                    ego[
                        row_offsets[within_radius] + RADIUS,
                        col_offsets[within_radius] + RADIUS
                    ] = b[within_radius]

                    flattened_grid = ego.ravel()

                    ego_maps.append(flattened_grid)
                    map_pos.append(step['position'])

                feats.append(state_featuers(info, b, i).astype(np.float32))
                ship_ids.append(ship_id)
                bots.append(bot_id)
                move_nums.append(move_number)
                totals.append(total)
                remaining.append(total - move_number)
                scans_so_far.append(move_number + extra)

        data = {
            'feats': np.array(feats),
            'ship': np.array(ship_ids),
            'bot': np.array(bots),
            'move': np.array(move_nums),
            'total': np.array(totals),
            'remaining': np.array(remaining),
            'scans_so_far': np.array(scans_so_far),
            'global_maps': np.array(global_maps),
            'ego_maps': np.array(ego_maps),
            'map_frame': np.array(map_frame),
            'map_pos': np.array(map_pos),
            'episodes': np.array(episodes, dtype=float),
            'layouts': np.array(layouts),
            'lost': np.array(lost_cells),
            'start': np.array(start_cells)
        }


    np.savez_compressed(DATA_FILE, **data)
    return data

                    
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

    if(random_number < probability):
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

def check_simulator(num_ships = 200):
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

        moves = simulate_our_b(info, b0, s, l, rng)
        fast_moves.append(moves)

    m1, e1 = mean_and_erros(p2_moves)
    m2, e2 = mean_and_erros(fast_moves)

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

    var = total / (len(values) - 1)

    return mean, 1.96 * math.sqrt(var / len(values))


def simulate_our_b(info, b, pos, lost, rng, already_scanned = False, first_move = None, policy = None):

    b = b.copy()
    moves = 0

    while(pos != lost) and (moves < MAX_MOVES):

        if not (already_scanned and moves == 0):
            b = scan_update(
                info, b, pos,
                detector(info, pos, lost, rng)
            )

        if (moves == 0) and first_move is not None:

            nxt = first_move

        elif policy is not None:
            nxt = policy(info, b, pos, rng)

        else:
            nxt = b_choice(info, b, pos, rng)

        pos = nxt
        moves += 1

    return moves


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
    return np.linalg.solve(x1.T @ x1 + penalty, x1.T @ y)

def mlp_forward(params, x):
    act = [x]
    h = x

    for k, (w, b) in enumerate(params):
        z = h @ w + b
        if(k < len(params) - 1):
            h = np.maximum(z, 0)
        else:
            h = z

        act.append(h)

    return h[:, 0], act

def mlp_backward(params, act, grad_out):
    grads = [None] * len(params)
    
    g = grad_out[:, None]
    indices = range(len(params))
    reversed_indices = reversed(indices)

    for k in reversed_indices:
        w, temp = params[k]
        grads[k] = [act[k].T @ g, g.sum(axis = 0)]
        
        if(k > 0):
            g = (g @ w.T) * (act[k] > 0)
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
        out, act = mlp_forward(params, x)
        grads = mlp_backward(params, act, mlp_loss_gradient(out, y, task))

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
                    down = mlp_loss(mlp_forward(params, x)[0], y, task)


                    params[k][j][idx] = old
                    numeric = (up - down) / (2 * eps)

                    analytic = grads[k][j][idx]
                    worst = max(worst, abs(numeric - analytic) / max(abs(numeric) + abs(analytic), 1e-8))


    app_report(f'Gradient check of our neural net backprop: worst relative error = {worst:.2e}')

def train_mlp(x_train, y_train, x_val, y_val, task, hidden = (64, 64), epochs = 60, lr = 1e-3, batch_size = 256, l2 = 1e-4, patience = 8, seed = 0):
    
    rng = np.random.default_rng(seed)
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
            out, act = mlp_forward(params, x_train[idx])
            grads = mlp_backward(params, act, mlp_loss_gradient(out, y_train[idx], task))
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
            bad = 0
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
        f'{pca_e["explained"][:2].sum() * 100:.1f}% (egocentric map, {e.shape[1]} dims); '
        f'50 components explain {pca_g["explained"][:50].sum() * 100:.1f}% / {pca_e["explained"][:50].sum() * 100:.1f}%')

    fig, axes = plt.subplots(1, 3, figsize = (16, 5.2))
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

    size = 2 * RADIUS + 1

    mean_ego = []

    for k in (0, 1):
        selected_e = e[map_bot == k]

        mean_values = selected_e.mean(axis=0)

        mean_matrix = mean_values.reshape(size, size)
        mean_ego.append(mean_matrix)

    fig, axes = plt.subplots(1, 3, figsize = (16, 5))

    v_max = max(mean_ego[0].max(), mean_ego[1].max())

    for a_x, k in zip(axes[:2], (0, 1)):

        im = a_x.imshow(mean_ego[k], cmap = 'Blues', vmin = 0, vmax = v_max, extent = [-RADIUS - 0.5, RADIUS + 0.5, RADIUS + 0.5, -RADIUS - 0.5])
        
        a_x.set_title(f'{BOT_NAMES[k]}: average belief around the bot')
        a_x.set_xlabel('column offset from bot')
        a_x.set_ylabel('row offset from bot')
        
        plt.colorbar(im, ax = a_x, fraction = 0.046)
    
    diff_map = mean_ego[1] - mean_ego[0]
    limit = np.abs(diff_map).max()

    im = axes[2].imshow(diff_map, cmap = 'RdBu_r', vmin =- limit, vmax = limit, extent = [-RADIUS - 0.5, RADIUS + 0.5, RADIUS + 0.5, -RADIUS - 0.5])
    axes[2].set_title('Our B minus Baseline B (red = more for Our B)')
    axes[2].set_xlabel('column offset from bot')
    plt.colorbar(im, ax = axes[2], fraction = 0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q1_average_egocentric_maps.png'), dpi = 200)
    plt.close()

    near = (np.abs(np.arange(size) - RADIUS)[:, None] <= 3) & (np.abs(np.arange(size) - RADIUS)[None, :] <= 3)

    is_near = (np.abs(np.arange(size) - RADIUS)[:, None] <= 3) & (np.abs(np.arange(size) - RADIUS)[None, :] <= 3)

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
        acc, low, high = bootstrap_by_ship(is_correct, ship_ids)
        results.append((name, acc, low, high))
        app_report(f'  {name:<42} test accuracy {acc * 100:5.1f}%  (95% CI {low * 100:.1f} - {high * 100:.1f})')
        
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

    for name, pca_, M in [('Logistic regression, global map PCA-50', pca_g, g), ('Logistic regression, egocentric map PCA-50', pca_e, e)]:
        z = pca_transform(pca_, M)
        z_mean, z_std = standardize_fit(z[tr_b])

        z = (z - z_mean) / z_std
        model = train_logistic(z[tr_b], map_bot[tr_b].astype(float))
        evaluate(name, logistic_logits(model, z[te_b]), te_b, map_ship[te_b], map_bot[te_b].astype(float))    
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
        acc, low, high = bootstrap_by_ship(mlp_correct[is_in_bin] * weights, ship[test1][is_in_bin])
        
        bin_acc.append((acc, low, high))
        app_report(f'    entropy {edges[k]:.2f} - {edges[k + 1]:.2f}: {acc * 100:.1f}% 'f'(CI {low * 100:.1f} - {high * 100:.1f}), {labels_bin.mean() * 100:.0f}% of these frames are Our B')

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


    train1 = np.flatnonzero(ours & np.isin(ship, split['train']))
    val1 = np.flatnonzero(ours & np.isin(ship, split['val']))
    test1 = np.flatnonzero(ours & np.isin(ship, split['test']))

    app_report(f'Our B frames: train {len(train1)}, val {len(val1)}, test {len(test1)} ' f'(from {len(split["train"])} / {len(split["val"])} / {len(split["test"])} ships)')

    x_mean, x_std = standardize_fit(feats[train1])
    x = (feats - x_mean) / x_std
    y_mean, y_std = y_all[train1].mean(), y_all[train1].std()

    predictions = {}

    rng = np.random.default_rng(SEED)
    predictions['Random guess'] = rng.choice(y_all[train1], size = len(test1))

    predictions['Always the average'] = np.full(len(test1), y_mean)

    best_lam, best_mse = None, float('inf')
    for lamb in [0.01, 0.1, 1, 10, 100, 1000]:
        
        w = train_ridge(x[train1], y_all[train1], lamb)
        mse = np.mean(((x[val1] @ w[:-1] + w[-1]) - y_all[val1])**2)
        
        if(mse < best_mse):
            best_lam, best_mse = lamb, mse
    w_ridge = train_ridge(x[train1], y_all[train1], best_lam)

    predictions['Ridge regression'] = x[test1] @ w_ridge[:-1] + w_ridge[-1]
    app_report(f'Ridge regression: best lambda on validation = {best_lam}')

    params, history = train_mlp(x[train1], (y_all[train1] - y_mean) / y_std, x[val1], (y_all[val1] - y_mean) / y_std, 'regression', hidden = (64, 64), epochs = 80, lr = 1e-3, patience = 10, seed = 2)

    model = {'params': params, 'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std}
    predictions['Neural net (64-64)'] = predict_remaining(model, feats[test1])
    
    app_report(f'Neural net trained for {len(history["val"])} epochs ')


    app_report('\nTest set (ships never seen in training):')
    rows = []
    y_te = y_all[test1]

    for name, pred in predictions.items():
        se = (pred - y_te) ** 2

        mse, low, high = bootstrap_by_ship(se, ship[test1])
        mae, mae_low, mae_high = bootstrap_by_ship(np.abs(pred - y_te), ship[test1])

        r2 = 1 - se.sum() / ((y_te - y_te.mean()) ** 2).sum()
        rows.append((name, mae, mae_low, mae_high))
        app_report(f'  {name:<22} MSE {mse:8.1f} (CI {low:.0f}-{high:.0f})   RMSE {math.sqrt(mse):5.1f}   'f'MAE {mae:5.1f} (CI {mae_low:.1f} - {mae_high:.1f})   R^2 {r2:+.3f}')

    train_pred = predict_remaining(model, feats[train1])

    app_report(f'  Neural net on TRAIN ships: RMSE {math.sqrt(np.mean((train_pred - y_all[train1]) ** 2)):.1f}, 'f'R^2 {1 - np.sum((train_pred - y_all[train1]) ** 2) / np.sum((y_all[train1] - y_all[train1].mean())**2):+.3f} ' f'(compare with the test numbers above)')

    plot_bars_with_ci([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows], [COLORS['other'], COLORS['other'], COLORS['Baseline B'], COLORS['Our B']], 'Mean absolute error (moves)', 'Predicting moves remaining for Our B: test-ship error', 'q2_model_comparison.png')

    plt.figure(figsize=(9, 5.5))
    plt.plot(np.arange(1, len(history['train']) + 1), history['train'], linewidth = 2, label = 'train', color = COLORS['Baseline B'])
    plt.plot(np.arange(1, len(history['val']) + 1), history['val'], linewidth = 2, label = 'validation', color = COLORS['Our B'])

    plt.xlabel('Epoch')
    plt.ylabel('MSE (standardized target)')
    plt.title('Neural net training: train vs validation loss')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q2_loss_curves.png'), dpi = 200)
    plt.close()


    pred = predictions['Neural net (64-64)']
    plt.figure(figsize=(8, 7))
    show = np.random.default_rng(3).choice(len(test1), size=min(4000, len(test1)), replace=False)
    plt.scatter(y_te[show], pred[show], s = 5, alpha = 0.25, color = COLORS['other'], edgecolors = 'none', label = 'test states')
    
    bins = np.quantile(pred, np.linspace(0, 1, 16))
    bin_of = np.clip(np.digitize(pred, bins) - 1, 0, 14)
    mean_pred = [pred[bin_of == k].mean() for k in range(15)]
    mean_true = [y_te[bin_of == k].mean() for k in range(15)]
    plt.plot(mean_true, mean_pred, marker = 'o', color = COLORS['Our B'], linewidth = 2, label = 'average actual, grouped by pred iction')
  
    top = np.percentile(y_te, 99)
    plt.plot([0, top], [0, top], color = 'black', linestyle='--', linewidth = 1, label = 'perfect')
    plt.xlim(0, top)
    plt.ylim(0, top)
    plt.xlabel('Actual moves remaining')
    plt.ylabel('Predicted moves remaining')
    plt.title('Neural net predictions on test ships')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q2_pred_vs_actual.png'), dpi = 200)
    plt.close()

    app_report('\nLearning curve (neural net, test RMSE vs number of training ships):')
    train_ships = np.array(sorted(split['train']))
    lc_rng = np.random.default_rng(4)
    lc_rng.shuffle(train_ships)
    sizes, test_rmse, train_rmse = [], [], []

    for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:

        k = max(5, int(frac * len(train_ships)))

        sub = np.flatnonzero(ours & np.isin(ship, train_ships[:k]))

        p_sub, _ = train_mlp(x[sub], (y_all[sub] - y_mean) / y_std, x[val1], (y_all[val1] - y_mean) / y_std, 'regression', epochs = 60, patience = 8, seed = 5)
        m_sub = {'params': p_sub, 'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std}

        test_rmse.append(math.sqrt(np.mean((predict_remaining(m_sub, feats[test1]) - y_te) ** 2)))
        train_rmse.append(math.sqrt(np.mean((predict_remaining(m_sub, feats[sub]) - y_all[sub]) ** 2)))
        sizes.append(k)
        app_report(f'  {k:4d} ships ({len(sub):6d} frames): train RMSE {train_rmse[-1]:.1f}, test RMSE {test_rmse[-1]:.1f}')


    plt.figure(figsize=(9, 5.5))
    plt.plot(sizes, train_rmse, marker = 'o', linewidth = 2, label = 'train', color = COLORS['Baseline B'])
    plt.plot(sizes, test_rmse, marker = 's', linewidth = 2, label = 'test (unseen ships)', color = COLORS['Our B'])
    plt.axhline(math.sqrt(np.mean((y_mean - y_te) ** 2)), color = COLORS['other'], linestyle = '--', label = 'always guess the average')

    plt.xscale('log')
    plt.xticks(sizes, [str(s) for s in sizes])
    plt.xlabel('Number of training ships')
    plt.ylabel('RMSE (moves)')
    plt.title('Learning curve of the neural net')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q2_learning_curve.png'), dpi = 200)
    plt.close()

    base_mse = np.mean((pred - y_te) ** 2)

    imp_rng = np.random.default_rng(6)
    importance = []

    for j in range(feats.shape[1]):
        shuffled = feats[test1].copy()
        shuffled[:, j] = imp_rng.permutation(shuffled[:, j])
        importance.append(np.mean((predict_remaining(model, shuffled) - y_te)**2) - base_mse)

    order = np.argsort(importance)
    plt.figure(figsize = (9, 7))
    plt.barh(np.arange(len(order)), np.array(importance)[order], color = COLORS['Our B'])
    plt.yticks(np.arange(len(order)), [FEATURE_NAMES[j] for j in order], fontsize=8)
    plt.xlabel('Increase in test MSE when this feature is shuffled')
    plt.title('Permutation importance (neural net)')
    plt.grid(axis = 'x', alpha = 0.3)


    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q2_feature_importance.png'), dpi = 200)
    plt.close()




    app_report('Most important features (test MSE increase when shuffled):')

    top_indices = order[::-1][:6]

    for j in top_indices:
        app_report(f'  {FEATURE_NAMES[j]:<34} + {importance[j]:.1f}')
    

    mc_check(data, split, model)

    return model

def predict_remaining(model, raw_feat):
    x = (raw_feat - model['x_mean']) / model['x_std']
    return mlp_forward(model['params'], x)[0] * model['y_std'] + model['y_mean']


def mc_check(data, split, model):
    rows = np.flatnonzero((data['bot'][data['map_frame']] == 1) & np.isin(data['ship'][data['map_frame']], split['test']) & (data['remaining'][data['map_frame']] > 0))

    picked = np.random.default_rng(7).choice(rows, size = min(150, len(rows)), replace = False)

    picked = picked[np.argsort(data['ship'][data['map_frame'][picked]])]

    rng = random.Random(SEED + 9)
    np_rng = np.random.default_rng(SEED + 9)
    mc_mean, mc_err, observed, predicted, const = [], [], [], [], []

    info = None
    info_ship = -1

    for k in picked:
        frame = data['map_frame'][k]
        s = data['ship'][frame]
        
        if(s != info_ship):
            info = ship_details(data['layouts'][s])
            info_ship = s

        b = data['global_maps'][k].astype(float)[info['flat']]
        b /= b.sum()
        pos = info['index'][tuple(data['map_pos'][k])]

        runs = []
        for t in range(40):
            lost = int(np_rng.choice(info['n'], p = b))
            runs.append(simulate_our_b(info, b, pos, lost, rng))

        m, e = mean_and_erros(runs)
        mc_mean.append(m)
        mc_err.append(e)
        observed.append(data['remaining'][frame])
        predicted.append(predict_remaining(model, data['feats'][frame][None, :].astype(float))[0])
        const.append(model['y_mean'])

    mc_mean, observed, predicted, const = map(np.array, (mc_mean, observed, predicted, const))
    app_report(f'\nMonte Carlo check on {len(picked)} test states ({40} re-runs each):')
    app_report(f'  average re-run result {mc_mean.mean():.1f} vs what actually happened {observed.mean():.1f} ' f'(should match if our fast simulator and belief are right; diff {mean_and_erros(observed - mc_mean)[0]:.1f} ' f'± {mean_and_erros(observed - mc_mean)[1]:.1f})')
    
    for name, guess in [('Neural net', predicted), ('Always the average', const), ('The one real outcome', observed)]:
        rmse = math.sqrt(np.mean((guess - mc_mean) ** 2))
        
        if(guess.std() > 0):
            correlation_matrix = np.corrcoef(guess, mc_mean)
            corr = correlation_matrix[0, 1]
        else:
            corr = float('nan')

        app_report(f'  {name:<22} vs true average: RMSE {rmse:5.1f}, correlation {corr:.3f}')

    app_report(f'  average 95% half-width of the Monte Carlo means: {np.mean(mc_err):.1f} moves')

    plt.figure(figsize=(8, 7))
    plt.errorbar(mc_mean, predicted, xerr = mc_err, fmt = 'o', markersize = 4, alpha = 0.6, color = COLORS['Our B'], ecolor = '#cccccc', label = 'test state (x error = Monte Carlo 95% CI)')
    top = max(mc_mean.max(), predicted.max()) * 1.05
    plt.plot([0, top], [0, top], color='black', linestyle='--', linewidth=1, label='perfect')
    plt.xlabel(f'True average moves remaining (mean of {40} re-runs)')
    plt.ylabel('Neural net prediction')
    plt.title('Does the model predict the AVERAGE number of moves?')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'q2_monte_carlo_check.png'), dpi = 200)
    plt.close()


def model_move_values(model, info, b, pos):
    neighnours = info['neighnours'][pos]

    features = []
    probabilities = []

    for i in neighnours:

        p_found = b[i]
        probabilities.append(p_found)

        walk = info['walk'][i]
        coords = info['c']

        nz = b > 0
        entropy = -np.sum(b[nz] * np.log(b[nz]))

        top10 = np.partition(b, -10)[-10:].sum()

        exp_walk = b @ walk
        std_walk = math.sqrt(max(b @ (walk - exp_walk) ** 2, 0))

        center = b @ coords
        spread = math.sqrt(b @ ((coords - center) ** 2).sum(axis = 1))
        to_center = math.sqrt(((coords[i] - center) ** 2).sum())

        radial = np.bincount(
            info['radial_bin'][i], weights=  b, minlength = len(RADIAL_EDGES) - 1
        )

        basic = [entropy, b.max(), top10, b[i], exp_walk, std_walk, walk[np.argmax(b)], b @ info['euclid'][i], spread, to_center, len(info['neighnours'][i]), info['n'], info['centrality'][i]]

        features.append(np.concatenate([basic, radial]))

    x = np.array(features)

    remaining = predict_remaining(model, x)
    probabilities = np.array(probabilities)

    values = 1 + (1 - probabilities) * remaining

    return neighnours, values









def model_policy(model):

    def policy(info, b, pos, rng):
        neighnours, values = model_move_values(model, info, b, pos)


        values = values.copy()

        if not hasattr(policy, "recent"):
            policy.recent = deque(maxlen = 6)


        for i, cell in enumerate(neighnours):

            if cell in policy.recent:
                values[i] += 8.0
        best = int(np.argmin(values))
        chosen = neighnours[best]

        policy.recent.append(pos)
        
        return chosen

    return policy


def cautious_policy(model):

    def policy(info, b, pos, rng):

        bot_move = b_choice(info, b, pos, rng)

        return bot_move

    return policy



def new_ship():

    start = p2.new_trial()
    lost = p2.init_lost_bot

    layout = []

    for row in p2.ship_layout:

        row_data = []
        for cell in row:
            row_data.append(cell == '*')
        layout.append(row_data)

    layout_array = np.array(layout)
    info = ship_details(layout_array)

    return info, info['index'][start], info['index'][lost]

def bonus(model):

    app_report('\nBonus: does the model ever prefer a different move?')
    random.seed(SEED + 20)
    rng = random.Random(SEED + 21)

    decisions = [] 
    ships = []

    for k in range(100):
        info, pos, lost = new_ship()
        ships.append((info, lost))

        b = b_start_belief(info, pos, lost, rng)
        moves = 0

        while (pos != lost) and (moves < MAX_MOVES):
            b = scan_update(info, b, pos, detector(info, pos, lost, rng))
            bot_move = b_choice(info, b, pos, rng)

            n, v = model_move_values(model, info, b, pos)

            best = n[int(np.argmin(v))]
            gain = v[n.index(bot_move)] - v.min()

            decisions.append((k, b.copy(), pos, bot_move, best, gain, len(n)))

            pos = bot_move
            moves += 1

    gains = []
    for d in decisions:
        gains.append(d[5])
    gains = np.array(gains)

    disagree = []
    for d in decisions:
        disagree.append(d[3] != d[4])
    disagree = np.array(disagree)

    choices = []
    for d in decisions:
        choices.append(d[6])
    choices = np.array(choices)

    app_report(f'{len(decisions)} decisions on {100} fresh ships: the model prefers a different move ' f'{disagree.mean() * 100:.1f}% of the time ' f'({np.mean(choices[disagree] > 1) * 100:.0f}% of those at cells with more than 1 neighbour)')

    if disagree.any():
        app_report(f'  predicted saving when it disagrees: median {np.median(gains[disagree]):.2f}, ' f'90th percentile {np.percentile(gains[disagree], 90):.2f}, max {gains[disagree].max():.2f} moves')

    check_ids = np.flatnonzero(disagree)
    check_ids = np.random.default_rng(8).choice(check_ids, size = min(150, len(check_ids)), replace = False)

    np_rng = np.random.default_rng(SEED + 22)

    gain_predicted, gain_actual, err_actual = [], [], []

    for d in check_ids:
        k, b, pos, bot_move, best, gain, _ = decisions[d]
        info = ships[k][0]
        diffs = []

        for r in range(60):
            lost = int(np_rng.choice(info['n'], p = b))
            seed = rng.randrange(10 ** 9)

            bot_moves = simulate_our_b(info, b, pos, lost, random.Random(seed), already_scanned = True, first_move = bot_move)
            model_moves = simulate_our_b(info, b, pos, lost, random.Random(seed), already_scanned = True, first_move = best)

            diffs.append(bot_moves - model_moves)

        m, e = mean_and_erros(diffs)
        gain_predicted.append(gain)
        gain_actual.append(m)
        err_actual.append(e)

    gain_predicted, gain_actual, err_actual = map(np.array, (gain_predicted, gain_actual, err_actual))

    better = np.mean(gain_actual - err_actual > 0)
    worse = np.mean(gain_actual + err_actual < 0)

    app_report(f'\nRollout check of {len(check_ids)} disagreements ({60} paired re-runs each):')
    app_report(f'  model predicted it saves {gain_predicted.mean():.2f} moves on average, ' f'it actually saved {mean_and_erros(gain_actual)[0]:.2f} ± {mean_and_erros(gain_actual)[1]:.2f}')
    app_report(f'  model move clearly better: {better * 100:.1f}%, clearly worse: {worse * 100:.1f}%, 'f'can not tell: {(1 - better - worse) * 100:.1f}%')

    if(len(gain_predicted) > 2):
        app_report(f'  correlation between predicted and actual saving: {np.corrcoef(gain_predicted, gain_actual)[0, 1]:.3f}')
    plt.figure(figsize=(8, 6.5))
    plt.errorbar(gain_predicted, gain_actual, yerr = err_actual, fmt = 'o', markersize = 4, alpha = 0.6, color = COLORS['Our B'], ecolor = '#cccccc', label = 'one disagreement (95% CI)')

    plt.axhline(0, color = 'black', linewidth = 1)
    top = max(gain_predicted.max(), 1)
    plt.plot([0, top], [0, top], color = 'black', linestyle = '--', linewidth = 1, label = 'model is exactly right')
    plt.xlabel("Predicted moves saved by the model's move")
    plt.ylabel("Actual moves saved (rollouts, > 0 = model's move better)")
    plt.title('When the model disagrees with Our B, is it right?')
    plt.legend()
    plt.grid(alpha = 0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, 'bonus_predicted_vs_actual_gain.png'), dpi = 200)
    plt.close()

    app_report(f'\nFull episodes on {150} more fresh ships (same ship, start and LostBot for every bot):')
    policies = [('Our B', None), ('Model-guided', model_policy(model)), ('Cautious model-guided', cautious_policy(model))]
    
    moves = {}
    for name, r in policies:
        moves[name] = []

    for t in range(150):
        info, start, lost = new_ship()
        seed = rng.randrange(10 ** 9)

        for name, policy in policies:
            r = random.Random(seed) 
            b0 = b_start_belief(info, start, lost, r)
            moves[name].append(simulate_our_b(info, b0, start, lost, r, policy = policy))
        
    labels, means, lows, highs = [], [], [], []
    for name, t in policies:
        m, e = mean_and_erros(moves[name])
        labels.append(name)
        means.append(m)
        
        lows.append(m - e)
        highs.append(m + e)
        
        capped = np.sum(np.array(moves[name]) >= MAX_MOVES)
        app_report(f'  {name:<22} {m:.1f} ± {e:.1f} moves  (hit the {MAX_MOVES}-move cap {capped} times)')
    
    for name, t in policies[1:]:
        d = np.array(moves[name]) - np.array(moves['Our B'])
        app_report(f'  {name} - Our B: {d.mean():+.1f} ± {mean_and_erros(d)[1]:.1f} moves per episode')
    plot_bars_with_ci(labels, means, lows, highs, [COLORS['Our B'], COLORS['extra'], COLORS['extra']], 'Average moves to find LostBot', f'Letting the model pick moves ({150} fresh ships)', 'bonus_policy_comparison.png')


if __name__ == "__main__":

    start_time = time.perf_counter()
    if os.path.exists(DATA_FILE) and not REGENERATE:
        print(f'Loading data from {DATA_FILE}')
        loaded = np.load(DATA_FILE)
        data = {key: loaded[key] for key in loaded.files}

    else:
        print(f'Making data: {SHIPS_NUMBER} ships x 2 bots, alpha = {A}')
        data = data_generation()
    
    app_report(f'Data: {len(data["episodes"])} episodes on {len(data["layouts"])} ships ' f'({GRID_SIZE}x{GRID_SIZE}, alpha = {A}), {len(data["feats"])} states, ' f'{len(data["map_frame"])} states with the full map kept')

    r = np.random.default_rng(SEED + 1)
    order = r.permutation(len(data['layouts']))
    n_train = int(0.7 * len(data['layouts']))
    n_val = int(0.15 * len(data['layouts']))

    split = {'train': order[:n_train].tolist(), 'val': order[n_train:n_train + n_val].tolist(), 'test': order[n_train + n_val:].tolist()}

    check_gradients()
    check_simulator()


    question1(data, split)
    model = question_2(data, split)
    bonus(model)


    end_time = time.perf_counter()
    total_runtime = end_time - start_time

    app_report("\n----------------------------")
    app_report(f"Total runtime: {total_runtime:.2f} seconds")
    app_report(f"Total runtime: {total_runtime / 60:.2f} minutes")
    app_report("----------------------------")

    with open(os.path.join(OUTPUT_FOLDER, 'results.txt'), 'w') as f:
        f.write('\n'.join(results_lines) + '\n')


