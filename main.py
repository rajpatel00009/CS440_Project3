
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


# Name: Raj Patel
# netid: rap378

# Name: Yug Patel 
# netid: yp517


GRID_SIZE = 30

K_values = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
A_values = [0.2] # the best value of alpha


MOVES = 0



# Create a new folder inside the current project folder
OUTPUT_FOLDER = "Results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)



K = 15 # radius for type a
A = 0.2 # alpha value for type b
COST = 1 # cost per step
TOTAL_COST = 0
SCANS = 0
move_history = []
move_history2 = []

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


# question 6 (movement is free): scan from the cell that is expected to leave us the least uncertain about where LostBot is

def run_type2_free(init_locator_bot, num_candidates=200):
    global TOTAL_COST, SCANS, MOVES

    cells = list(cells_to_probs.keys())
    index = {cell: i for i, cell in enumerate(cells)}
    coords = np.array(cells, dtype=float)
    scanned = set()

    move_history.append({
        'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})
    move_history2.append({
        'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': None})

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
        MOVES += 1
        move_history.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})
        move_history2.append({'position': init_locator_bot, 'probabilities': cells_to_probs.copy(), 'result': result})
    # the final scan on LostBot's cell that says "found"
    SCANS += 1

    TOTAL_COST += COST * 0.5
    return SCANS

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

def save_episode_data(episode_id, history, total_moves):
    file_name = os.path.join(OUTPUT_FOLDER, "episode_data.csv")
    file_exists = os.path.isifile(file_name)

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
                "Remaining moves": total_moves - move_number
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
    
    b_strategies = [('Baseline B', run_type2), ('Our B', run_type2_improved), ('Free-move B', run_type2_free)]
    b_cost = {name: [] for name, _ in b_strategies}
    b_scans = {name: [] for name, _ in b_strategies}

    for A in A_values:
        costs = {name: [] for name, _ in b_strategies}
        scans = {name: [] for name, _ in b_strategies}

        for t in range(NUM_TRIALS_B):
            start = new_trial()
            MOVES = 0
            print('new one starts here \n')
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