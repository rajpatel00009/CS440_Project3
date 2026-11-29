import random
import math
import random
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import time

from grid_generator import setup_grid



# Name: Raj Patel
# netid: rap378

# Name: Yug Patel 
# netid: yp517



# Who worked on what:

# Yug:
# Set up the ship generator from Project 1 and place LocatorBot and LostBot
# Write the Type A detector and the possible-cells update
# Write the Type B detector and the probability (Bayes) update
# Implement Baseline A and Baseline B
# Make the graphs with error bars
# Write-up: Introduction and summary of results
# Write-up: Choosing the range of k and α


# Raj:
# Design and implement our Type A and Type B strategy
# Implement the free-movement versions of both strategies
# Set up the experiments: same ship for all strategies, loops over k and α, multiple trials
# Test, debug, and fix issues
# Write-up: Knowledge base update rules for Type A and Type B
# Write-up: Explaining our strategies
# Write-up: Analyzing the Type A and Type B results
# Write-up: Comparing the two detectors at their best settings


# to run the code faster make GRID_SIZE, NUM_TRIALS_A and NUM_TRIALS_B smaller 

GRID_SIZE = 30

K_values = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
A_values = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1, 2]

K = 15 # radius for type a
A = 3 # alpha value for type b
COST = 1 # cost per step
TOTAL_COST = 0
SCANS = 0

NUM_TRIALS_A = 300   # trials per K
NUM_TRIALS_B = 200   # trials per alpha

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

# this detector will ping when the bot we are looking for is in radius of K 
def type1_detector(curr_locator_bot):
    global TOTAL_COST, SCANS
    cells = []
    r, c = curr_locator_bot
    TOTAL_COST += COST * 0.5
    SCANS += 1

    if(curr_locator_bot == init_lost_bot):
        return (0, [])
    
    min_row = r - K if (r - K >= 0) else 0
    max_row = r + K if (r + K < GRID_SIZE) else GRID_SIZE - 1 

    min_col =  c - K if (c - K >= 0) else 0
    max_col = c + K if (c + K < GRID_SIZE) else GRID_SIZE - 1 
    
    for i in range(min_row, max_row + 1):
        for j in range(min_col, max_col + 1):
            if (grid[i][j] != '*') and ((i, j) not in impossible_cells):
                cells.append((i, j))

    for cell in cells:
        r1, c1 = cell
        if(grid[r1][c1] == 'l'):
            return (1, cells)
    
    return (-1, cells)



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

def run_type1(init_locator_bot):
    global TOTAL_COST

    possible_cells = set(open_positions())

    ping = type1_detector(init_locator_bot)

    while (ping[0] != 0):
        possible_cells.discard(init_locator_bot)   
        possible_cells = update_possible(possible_cells, ping)

        if not possible_cells:
            print("No possible cells left")
            break

        picked = nearest_cell(init_locator_bot, possible_cells)

        dist = distance_between_cells(init_locator_bot, picked)
        TOTAL_COST += COST * dist
        init_locator_bot = picked

        ping = type1_detector(picked)

    return TOTAL_COST

def run_type2(init_locator_bot):
    global TOTAL_COST, SCANS

    while init_locator_bot != init_lost_bot:

        result = type2_detector(init_locator_bot)
        count_probability(init_locator_bot, result)

        best_prob = max(cells_to_probs.values()) # the max probability

        best_cells = [] # cells having best probability
        for cell in cells_to_probs:
            if(cells_to_probs[cell] == best_prob):
                best_cells.append(cell)
        best_cell = nearest_cell(init_locator_bot, best_cells) # pick the closest one

        dist = distance_between_cells(init_locator_bot, best_cell)
        TOTAL_COST += COST * dist
        init_locator_bot = best_cell

    # the final scan on LostBot's cell that says "found"
    TOTAL_COST += COST * 0.5
    SCANS += 1
    return TOTAL_COST

def run_type1_improved(init_locator_bot):
    global TOTAL_COST

    possible_cells = set(open_positions())

    ping = type1_detector(init_locator_bot)

    while (ping[0] != 0):
        possible_cells.discard(init_locator_bot)  
        was_ping = (ping[0] == 1)
        possible_cells = update_possible(possible_cells, ping)

        if not possible_cells:
            print("No possible cells left")
            break

        min_dist = min(distance_between_cells(init_locator_bot, cell)
            for cell in possible_cells
        )
        nearest_cells = [cell for cell in possible_cells
            if distance_between_cells(init_locator_bot, cell) == min_dist
        ]

        if was_ping and len(possible_cells) > 1:
            edge_cells = find_edges(init_locator_bot)
            candidates = list(set(edge_cells + nearest_cells))

            picked = max(
                candidates,
                key=lambda cell: calculate_score(
                    init_locator_bot, cell, possible_cells
                )
            )

            if (calculate_score(init_locator_bot, picked, possible_cells) <= 0):
                picked = random.choice(nearest_cells)
        else:
            picked = random.choice(nearest_cells)

        dist = distance_between_cells(init_locator_bot, picked)
        TOTAL_COST += COST * dist
        init_locator_bot = picked

        ping = type1_detector(picked)

    return TOTAL_COST

# question 6 (movement is free): scan from the cell that is expected to rule out
# the most possible cells, wherever it is on the ship
def run_type1_free(init_locator_bot):
    cells = open_positions()
    rows = np.array([r for r, c in cells])
    cols = np.array([c for r, c in cells])

    possible_cells = set(cells)

    ping = type1_detector(init_locator_bot)

    while (ping[0] != 0):
        possible_cells.discard(init_locator_bot)   # not found here
        possible_cells = update_possible(possible_cells, ping)

        if not possible_cells:
            print("No possible cells left")
            break

        if (len(possible_cells) == 1):
            picked = next(iter(possible_cells))
        else:
            # count how many possible cells are inside the square of every cell at once,
            # using a 2D running total (prefix sum) of the possible cells
            mask = np.zeros((GRID_SIZE + 1, GRID_SIZE + 1))
            for r, c in possible_cells:
                mask[r + 1][c + 1] = 1
            prefix = mask.cumsum(0).cumsum(1)

            r0 = np.clip(rows - K, 0, GRID_SIZE - 1)
            r1 = np.clip(rows + K, 0, GRID_SIZE - 1) + 1
            c0 = np.clip(cols - K, 0, GRID_SIZE - 1)
            c1 = np.clip(cols + K, 0, GRID_SIZE - 1) + 1
            inside = prefix[r1, c1] - prefix[r0, c1] - prefix[r1, c0] + prefix[r0, c0]

            # same expected-eliminated formula as calculate_score, for every cell at once
            total = len(possible_cells)
            outside = total - inside
            is_possible = np.array([cell in possible_cells for cell in cells])
            score = np.where(is_possible,
                             total - ((inside - 1)**2 + outside**2) / total,
                             2 * inside * outside / total)
            best = np.flatnonzero(score == score.max()).tolist()
            picked = cells[random.choice(best)]

        init_locator_bot = picked   # moving is free, so no move cost
        ping = type1_detector(init_locator_bot)

    return SCANS

# instead of traveling to the cell with high prob, travel to the one which is near and run the detector more than one time in the start so that we can have 
#  better estimate in the start. ONce we have more data we can travel more, and we can do less detector operation 

def run_type2_improved(init_locator_bot):
    global TOTAL_COST, SCANS

    if(init_locator_bot != init_lost_bot):
        # initially do two additional readings
        for i in range(2):
            result = type2_detector(init_locator_bot)
            count_probability(init_locator_bot, result)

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

        dist = distance_between_cells(init_locator_bot, best_cell)
        TOTAL_COST += COST * dist
        init_locator_bot = best_cell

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


# question 6 (movement is free): scan from the cell that is expected to leave us the least uncertain about where LostBot is

def run_type2_free(init_locator_bot, num_candidates=200):
    global TOTAL_COST, SCANS

    cells = list(cells_to_probs.keys())
    index = {cell: i for i, cell in enumerate(cells)}
    coords = np.array(cells, dtype=float)
    scanned = set()

    while init_locator_bot != init_lost_bot:
        result = type2_detector(init_locator_bot)
        count_probability(init_locator_bot, result)
        scanned.add(index[init_locator_bot])

        probs = np.array([cells_to_probs[cell] for cell in cells])

        # candidates: the most likely cells (never one we already scanned from)
        order = np.argsort(-probs)
        candidates = [i for i in order if i not in scanned][:num_candidates]
        cand = np.array(candidates)

        # ping chance from each candidate to every cell
        dists = np.sqrt(((coords[cand][:, None, :] - coords[None, :, :])**2).sum(axis=2))
        ping_matrix = np.exp(-A * (dists - 1))
        ping_matrix[np.arange(len(cand)), cand] = 0          
        no_ping_matrix = 1 - ping_matrix
        no_ping_matrix[np.arange(len(cand)), cand] = 0

        h_ping, p_ping = entropy_rows(ping_matrix * probs[None, :])
        h_no, p_no = entropy_rows(no_ping_matrix * probs[None, :])
        expected_entropy = p_ping * h_ping + p_no * h_no  
        
        best = np.flatnonzero(expected_entropy == expected_entropy.min()).tolist()
        init_locator_bot = cells[cand[random.choice(best)]]   # moving is free, so no move cost

    # the final scan on LostBot's cell that says "found"
    SCANS += 1
    TOTAL_COST += COST * 0.5
    return SCANS

# intial grid with all open cells
#  experiments 
# make a new ship and place LocatorBot and LostBot on two different random open cells
def new_trial():
    global grid, init_lost_bot
    grid = setup_grid(GRID_SIZE)
    _distance_cache.clear()
    init_locator_bot, init_lost_bot = random.sample(open_positions(), 2)
    grid[init_locator_bot[0]][init_locator_bot[1]] = 'b'
    grid[init_lost_bot[0]][init_lost_bot[1]] = 'l'
    return init_locator_bot


# reset everything one run needs, run the strategy, and return (total cost, number of scans)
def run_strategy(strategy, init_locator_bot):
    global TOTAL_COST, SCANS, cells_to_probs, impossible_cells
    TOTAL_COST = 0
    SCANS = 0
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
    plt.savefig(filename, dpi=200)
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
    plt.savefig(filename, dpi=200)
    plt.close()


if __name__ == "__main__":

    start_time = time.perf_counter()


    # ---- Type A: loop over K (alpha does not affect Type A) ----
    a_strategies = [('Baseline A', run_type1), ('Our A', run_type1_improved), ('Free-move A', run_type1_free)]
    a_cost = {name: [] for name, _ in a_strategies}    # a_cost[name][i] = list of costs at K_values[i]
    a_scans = {name: [] for name, _ in a_strategies}   # same, but number of scans

    for K in K_values:
        costs = {name: [] for name, _ in a_strategies}
        scans = {name: [] for name, _ in a_strategies}
        for t in range(NUM_TRIALS_A):
            start = new_trial()   # same ship and start for all strategies
            for name, strategy in a_strategies:
                cost, n_scans = run_strategy(strategy, start)
                costs[name].append(cost)
                scans[name].append(n_scans)
        for name, _ in a_strategies:
            a_cost[name].append(costs[name])
            a_scans[name].append(scans[name])
        print(f'K = {K}: '
              f'cost Baseline A {mean_and_error(costs["Baseline A"])[0]:.1f}, Our A {mean_and_error(costs["Our A"])[0]:.1f} | '
              f'scans Baseline A {mean_and_error(scans["Baseline A"])[0]:.1f}, Our A {mean_and_error(scans["Our A"])[0]:.1f}, '
              f'Free-move A {mean_and_error(scans["Free-move A"])[0]:.1f}')

    # ---- Type B: loop over alpha (K does not affect Type B) ----
    b_strategies = [('Baseline B', run_type2), ('Our B', run_type2_improved), ('Free-move B', run_type2_free)]
    b_cost = {name: [] for name, _ in b_strategies}
    b_scans = {name: [] for name, _ in b_strategies}

    for A in A_values:
        costs = {name: [] for name, _ in b_strategies}
        scans = {name: [] for name, _ in b_strategies}
        for t in range(NUM_TRIALS_B):
            start = new_trial()
            for name, strategy in b_strategies:
                cost, n_scans = run_strategy(strategy, start)
                costs[name].append(cost)
                scans[name].append(n_scans)
        for name, _ in b_strategies:
            b_cost[name].append(costs[name])
            b_scans[name].append(scans[name])
        print(f'alpha = {A}: '
              f'cost Baseline B {mean_and_error(costs["Baseline B"])[0]:.1f}, Our B {mean_and_error(costs["Our B"])[0]:.1f} | '
              f'scans Baseline B {mean_and_error(scans["Baseline B"])[0]:.1f}, Our B {mean_and_error(scans["Our B"])[0]:.1f}, '
              f'Free-move B {mean_and_error(scans["Free-move B"])[0]:.1f}')

    # Q3: cost vs K
    plot_lines(K_values, {n: a_cost[n] for n in ['Baseline A', 'Our A']},
               'K (detector radius)', 'Average discovery cost',
               f'Type A: cost vs K (D = {GRID_SIZE}, {NUM_TRIALS_A} trials per K)', 'q3_cost_vs_k.png')

    # Q4: cost vs alpha (log scale so the small alphas are readable)
    plot_lines(A_values, {n: b_cost[n] for n in ['Baseline B', 'Our B']},
               'Alpha', 'Average discovery cost',
               f'Type B: cost vs alpha (D = {GRID_SIZE}, {NUM_TRIALS_B} trials per alpha)', 'q4_cost_vs_alpha.png', log_x=True)

    # Q5: each detector at its best setting (best K / best alpha for our strategies)
    best_k = min(range(len(K_values)), key=lambda i: mean_and_error(a_cost['Our A'][i])[0])
    best_a = min(range(len(A_values)), key=lambda i: mean_and_error(b_cost['Our B'][i])[0])
    plot_bars(['Baseline A', 'Our A', 'Baseline B', 'Our B'],
              [a_cost['Baseline A'][best_k], a_cost['Our A'][best_k], b_cost['Baseline B'][best_a], b_cost['Our B'][best_a]],
              'Average discovery cost',
              f'Best settings: K = {K_values[best_k]}, alpha = {A_values[best_a]}', 'q5_best_comparison.png')

    # Q6: movement is free, only scans count
    plot_lines(K_values, a_scans, 'K (detector radius)', 'Average number of scans',
               f'Type A, movement free: scans vs K (D = {GRID_SIZE})', 'q6_scans_vs_k.png')
    plot_lines(A_values, b_scans, 'Alpha', 'Average number of scans',
               f'Type B, movement free: scans vs alpha (D = {GRID_SIZE})', 'q6_scans_vs_alpha.png', log_x=True)

    # Q6: which detector wins when tuned optimally (best K / best alpha for the free-move strategies)
    best_k_free = min(range(len(K_values)), key=lambda i: mean_and_error(a_scans['Free-move A'][i])[0])
    best_a_free = min(range(len(A_values)), key=lambda i: mean_and_error(b_scans['Free-move B'][i])[0])
    plot_bars(['Free-move A', 'Free-move B'],
              [a_scans['Free-move A'][best_k_free], b_scans['Free-move B'][best_a_free]],
              'Average number of scans',
              f'Movement free, best settings: K = {K_values[best_k_free]}, alpha = {A_values[best_a_free]}',
              'q6_best_comparison.png')


    end_time = time.perf_counter()

    total_runtime = end_time - start_time

    print("\n----------------------------")
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"Total runtime: {total_runtime / 60:.2f} minutes")
    print("----------------------------")