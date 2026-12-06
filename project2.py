
# project 3


import random
import math
import numpy as np
from collections import deque
from grid_generator import setup_grid
import os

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

    if total == 0:
        raise ValueError("All probabilities became zero!")

    for cell in cells_to_probs:
        cells_to_probs[cell] /= total

    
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


def next_move(cell1, cell2): # gievn current position and position of losted bot, give the best possible next cell
    r1, c1 = cell1
    neighbours = []
    temp = [(r1 - 1, c1), (r1, c1 - 1), (r1, c1 + 1), (r1 + 1, c1)]


    for c in temp:
        r3, c3 = c
        if(0 <= r3 < GRID_SIZE) and (0 <= c3 < GRID_SIZE) and (grid[r3][c3] != '*'):
            neighbours.append((r3, c3))

    closest_cell = min(
        neighbours,
        key=lambda cell: distance_between_cells(cell, cell2),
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

        if next_best_cell is None:
            raise ValueError("Bot has no valid neighboring cell!")

        if grid[next_best_cell[0]][next_best_cell[1]] == '*':
            raise ValueError("Bot attempted to enter a blocked cell!")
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
        
        if next_best_cell is None:
            raise ValueError("Bot has no valid neighboring cell!")

        if grid[next_best_cell[0]][next_best_cell[1]] == '*':
            raise ValueError("Bot attempted to enter a blocked cell!")
                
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
    return TOTAL_COST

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


