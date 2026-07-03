"""Hybrid move-selection logic for the Battlesnake.

The served policy uses fast deterministic safety scoring first: flood-fill
space, Voronoi control, food races, tail reachability, and head-to-head risk.
The embedded linear model remains as a small tie-breaker.

Board coordinates: ``(0, 0)`` is the bottom-left corner.
  up    -> y + 1
  down  -> y - 1
  left  -> x - 1
  right -> x + 1

Game-state schema reference: https://docs.battlesnake.com/api
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

Point = Tuple[int, int]

DIRECTIONS: Dict[str, Point] = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}

# Penalty applied to a move that could lose a head-to-head collision.
HEAD_TO_HEAD_PENALTY = 10_000
# Below this health we start actively steering toward food.
HUNGRY_THRESHOLD = 45
STARVING_THRESHOLD = 25
SPACE_BUFFER = 3
MIN_SURVIVAL_SPACE_RATIO = 0.75


def get_info() -> Dict[str, str]:
    """Appearance + metadata returned from ``GET /``."""
    return {
        "apiversion": "1",
        "author": "hackathon",
        "color": "#6434eb",
        "head": "smart-caterpillar",
        "tail": "weight",
        "version": "0.6.0",
    }


def choose_move(game_state: Dict) -> str:
    """Return the next move.

    The trained model is useful as a tie-breaker, but tournament survival comes
    first: rank only legal, reasonably safe moves with deterministic board
    signals, then add the model as a small preference signal.
    """
    return choose_move_heuristic(game_state)


def choose_move_heuristic(game_state: Dict) -> str:
    """Return the next move for the current turn."""
    board = game_state["board"]
    you = game_state["you"]
    width: int = board["width"]
    height: int = board["height"]

    head: Point = (you["head"]["x"], you["head"]["y"])
    my_length: int = you["length"]
    health: int = you["health"]

    foods = [(f["x"], f["y"]) for f in board["food"]]
    occupied = _blocked_cells_after_tail_move(board["snakes"], you["id"], foods)
    solid_occupied = _occupied_cells(board["snakes"])
    danger = _head_to_head_cells(board["snakes"], you["id"], my_length)
    enemies = [s for s in board["snakes"] if s["id"] != you["id"]]
    enemy_heads = [(s["head"]["x"], s["head"]["y"]) for s in enemies]
    enemy_dist = _bfs_dist(enemy_heads, solid_occupied, width, height) if enemy_heads else {}
    kill_cells = _winning_head_to_head_cells(enemies, my_length)
    food_dist = _bfs_dist(foods, occupied, width, height) if foods else {}
    my_tail = (you["body"][-1]["x"], you["body"][-1]["y"])
    center = ((width - 1) / 2, (height - 1) / 2)

    best_move = None
    best_score = float("-inf")

    for move, (dx, dy) in DIRECTIONS.items():
        nxt = (head[0] + dx, head[1] + dy)

        if not _in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue

        full_space = _flood_fill(nxt, occupied, width, height, limit=width * height)
        safe_space = min(full_space, my_length + SPACE_BUFFER)
        escape_routes = _escape_routes(nxt, occupied, width, height)
        tail_dist = _bfs_dist([nxt], occupied, width, height).get(my_tail, _BIG)
        tail_reachable = tail_dist < _BIG
        voronoi, contested = _voronoi_score(nxt, enemy_dist, occupied, width, height)
        next_safe = _next_turn_safety(nxt, occupied, danger, width, height)
        enemy_pressure = _enemy_pressure(nxt, enemies, occupied, foods, my_length, width, height)
        choke_penalty = _choke_penalty(full_space, escape_routes, next_safe, tail_reachable, my_length)
        cut_risk = _cutoff_risk(nxt, enemies, occupied, width, height)
        growth_risk = _growth_trap_penalty(nxt, foods, board["snakes"], you["id"], width, height)
        future_space = _future_best_space(nxt, occupied, danger, foods, my_tail, width, height)
        score = float(
            safe_space * 18
            + full_space * 1.5
            + voronoi * 3
            + escape_routes * 26
            + next_safe * 18
            + future_space * 1.2
            - contested * 0.6
            - enemy_pressure
            - choke_penalty
            - cut_risk
            - growth_risk
        )

        if nxt in danger:
            score -= HEAD_TO_HEAD_PENALTY

        if full_space < my_length + SPACE_BUFFER:
            score -= 850
        if full_space < max(3, int(my_length * MIN_SURVIVAL_SPACE_RATIO)):
            score -= 1_800
        if escape_routes == 0:
            score -= 400

        if tail_reachable:
            score += 130
            if health >= HUNGRY_THRESHOLD:
                score += max(0, my_length + SPACE_BUFFER - tail_dist) * 9
        else:
            score -= 90

        wall_dist = min(nxt[0], width - 1 - nxt[0], nxt[1], height - 1 - nxt[1])
        score += wall_dist * 10

        nearest_enemy_head = min(
            (_manhattan(nxt, (s["head"]["x"], s["head"]["y"])) for s in enemies),
            default=width + height,
        )
        if nearest_enemy_head == 1:
            score -= 55
        if nxt in kill_cells:
            score += 240
        if len(enemies) == 1 and my_length > enemies[0]["length"]:
            score += _duel_pressure_bonus(nxt, enemies[0], occupied, width, height)

        # Eat when it matters, but do not sprint into tiny pockets for snacks.
        if foods:
            nearest_now = min(_manhattan(head, f) for f in foods)
            nearest_next = min(_manhattan(nxt, f) for f in foods)
            food_delta = nearest_now - nearest_next
            if health < STARVING_THRESHOLD:
                score += food_delta * 70
            elif health < HUNGRY_THRESHOLD:
                score += food_delta * 35
            else:
                score += food_delta * 6
            if nxt in foods and full_space >= my_length:
                score += 120 if health < HUNGRY_THRESHOLD else 30
            if nearest_next <= 2 and food_dist:
                score += _food_race_score(nxt, foods, enemy_dist, health, my_length, enemies)
            score += _contested_food_score(nxt, foods, enemy_dist, health, my_length, enemies)

        score -= (_distance_to_center(nxt, center) * 2.0)

        try:
            score += _model_score(game_state, move) * 0.015
        except Exception:  # noqa: BLE001 - never let scoring break a turn
            pass

        if score > best_score:
            best_score = score
            best_move = move

    # No safe move found -> we're cornered. Move up and hope for the best.
    return best_move or "up"


def _occupied_cells(snakes: List[Dict]) -> Set[Point]:
    """All cells currently filled by any snake's body.

    We keep tails occupied too; they only free up *next* turn and treating them
    as solid is the conservative, safe choice for a base bot.
    """
    occupied: Set[Point] = set()
    for snake in snakes:
        for seg in snake["body"]:
            occupied.add((seg["x"], seg["y"]))
    return occupied


def _blocked_cells_after_tail_move(
    snakes: List[Dict],
    my_id: str,
    foods: Optional[List[Point]] = None,
) -> Set[Point]:
    """Cells that should be treated as blocked for our next move.

    Our own tail normally moves away as our head advances, so following it is
    often the only correct escape. Enemy tails are freed only when that enemy
    cannot eat on the same turn.
    """
    food_set = set(foods or [])
    blocked: Set[Point] = set()
    for snake in snakes:
        body = snake["body"]
        if snake["id"] == my_id or not _can_eat_next_turn(snake, food_set):
            body = body[:-1]
        for seg in body:
            blocked.add((seg["x"], seg["y"]))
    return blocked


def _can_eat_next_turn(snake: Dict, foods: Set[Point]) -> bool:
    if not foods:
        return False
    head = (snake["head"]["x"], snake["head"]["y"])
    return any((head[0] + dx, head[1] + dy) in foods for dx, dy in DIRECTIONS.values())


def _head_to_head_cells(snakes: List[Dict], my_id: str, my_length: int) -> Set[Point]:
    """Cells adjacent to enemy heads that are >= our length.

    Moving onto one of these risks a head-to-head collision we would lose or
    tie, so they are heavily penalized (but not forbidden - sometimes it's the
    only move).
    """
    danger: Set[Point] = set()
    for snake in snakes:
        if snake["id"] == my_id:
            continue
        if snake["length"] < my_length:
            continue
        ehead = (snake["head"]["x"], snake["head"]["y"])
        for dx, dy in DIRECTIONS.values():
            danger.add((ehead[0] + dx, ehead[1] + dy))
    return danger


def _winning_head_to_head_cells(enemies: List[Dict], my_length: int) -> Set[Point]:
    """Cells where we can eliminate a shorter snake in a head-to-head."""
    cells: Set[Point] = set()
    for snake in enemies:
        if snake["length"] >= my_length:
            continue
        ehead = (snake["head"]["x"], snake["head"]["y"])
        for dx, dy in DIRECTIONS.values():
            cells.add((ehead[0] + dx, ehead[1] + dy))
    return cells


def _escape_routes(p: Point, occupied: Set[Point], width: int, height: int) -> int:
    """Count immediately available exits from a candidate cell."""
    return sum(
        1
        for dx, dy in DIRECTIONS.values()
        if _in_bounds((p[0] + dx, p[1] + dy), width, height)
        and (p[0] + dx, p[1] + dy) not in occupied
    )


def _voronoi_score(
    start: Point,
    enemy_dist: Dict[Point, int],
    occupied: Set[Point],
    width: int,
    height: int,
) -> Tuple[int, int]:
    """Return cells we reach first and cells reached at the same time."""
    my_dist = _bfs_dist([start], occupied, width, height)
    control = 0
    contested = 0
    for cell, dist in my_dist.items():
        enemy = enemy_dist.get(cell, _BIG)
        if dist < enemy:
            control += 1
        elif dist == enemy:
            contested += 1
    return control, contested


def _next_turn_safety(
    start: Point,
    occupied: Set[Point],
    danger: Set[Point],
    width: int,
    height: int,
) -> int:
    """How many reasonable moves remain after moving to ``start``."""
    blocked = set(occupied)
    blocked.add(start)
    safe = 0
    for dx, dy in DIRECTIONS.values():
        nxt = (start[0] + dx, start[1] + dy)
        if not _in_bounds(nxt, width, height):
            continue
        if nxt in blocked or nxt in danger:
            continue
        safe += 1
    return safe


def _enemy_pressure(
    start: Point,
    enemies: List[Dict],
    occupied: Set[Point],
    foods: List[Point],
    my_length: int,
    width: int,
    height: int,
) -> float:
    """Penalty for enemy moves that can immediately pressure our new head."""
    food_set = set(foods)
    pressure = 0.0
    around_start = {
        (start[0] + dx, start[1] + dy)
        for dx, dy in DIRECTIONS.values()
        if _in_bounds((start[0] + dx, start[1] + dy), width, height)
    }
    for enemy in enemies:
        ehead = (enemy["head"]["x"], enemy["head"]["y"])
        enemy_blocked = set(occupied)
        enemy_tail = (enemy["body"][-1]["x"], enemy["body"][-1]["y"])
        if not _can_eat_next_turn(enemy, food_set):
            enemy_blocked.discard(enemy_tail)

        for dx, dy in DIRECTIONS.values():
            nxt = (ehead[0] + dx, ehead[1] + dy)
            if not _in_bounds(nxt, width, height) or nxt in enemy_blocked:
                continue
            if nxt == start and enemy["length"] >= my_length:
                pressure += HEAD_TO_HEAD_PENALTY
            elif nxt in around_start:
                pressure += 42 if enemy["length"] >= my_length else 16
    return pressure


def _choke_penalty(
    full_space: int,
    escape_routes: int,
    next_safe: int,
    tail_reachable: bool,
    my_length: int,
) -> float:
    """Extra penalty for moving through one-cell gates into fragile pockets."""
    penalty = 0.0
    if escape_routes <= 1:
        penalty += 180
    if next_safe <= 1:
        penalty += 160
    if full_space < my_length * 2:
        penalty += 220
    if not tail_reachable and (escape_routes <= 1 or full_space < my_length * 3):
        penalty += 180
    return penalty


def _duel_pressure_bonus(
    start: Point,
    enemy: Dict,
    occupied: Set[Point],
    width: int,
    height: int,
) -> float:
    """In a favorable duel, prefer moves that shrink the enemy's options."""
    ehead = (enemy["head"]["x"], enemy["head"]["y"])
    dist = _manhattan(start, ehead)
    enemy_exits = _escape_routes(ehead, occupied, width, height)
    bonus = max(0, 7 - dist) * 18
    if enemy_exits <= 1:
        bonus += 90
    elif enemy_exits == 2:
        bonus += 35
    return float(bonus)


def _cutoff_risk(
    start: Point,
    enemies: List[Dict],
    occupied: Set[Point],
    width: int,
    height: int,
) -> float:
    """Penalty when enemies can occupy our scarce exits next turn."""
    exits = [
        (start[0] + dx, start[1] + dy)
        for dx, dy in DIRECTIONS.values()
        if _in_bounds((start[0] + dx, start[1] + dy), width, height)
        and (start[0] + dx, start[1] + dy) not in occupied
    ]
    if len(exits) > 2:
        return 0.0

    enemy_next: Set[Point] = set()
    for enemy in enemies:
        ehead = (enemy["head"]["x"], enemy["head"]["y"])
        for dx, dy in DIRECTIONS.values():
            nxt = (ehead[0] + dx, ehead[1] + dy)
            if _in_bounds(nxt, width, height) and nxt not in occupied:
                enemy_next.add(nxt)

    threatened = sum(1 for cell in exits if cell in enemy_next)
    if threatened == 0:
        return 0.0
    if threatened >= len(exits):
        return 520.0
    return 180.0


def _growth_trap_penalty(
    start: Point,
    foods: List[Point],
    snakes: List[Dict],
    my_id: str,
    width: int,
    height: int,
) -> float:
    """Eating keeps our tail in place; penalize food that creates a pocket."""
    if start not in foods:
        return 0.0

    occupied_if_growing = _occupied_cells(snakes)
    occupied_if_growing.discard(start)
    space_after_growth = _flood_fill(start, occupied_if_growing, width, height, limit=width * height)
    my_length = next((snake["length"] for snake in snakes if snake["id"] == my_id), 1)
    if space_after_growth < my_length + SPACE_BUFFER:
        return 650.0
    if space_after_growth < my_length * 2:
        return 220.0
    return 0.0


def _future_best_space(
    start: Point,
    occupied: Set[Point],
    danger: Set[Point],
    foods: List[Point],
    my_tail: Point,
    width: int,
    height: int,
) -> int:
    """Best reachable space after one more safe move from ``start``."""
    blocked_next = set(occupied)
    blocked_next.add(start)
    if start in foods:
        blocked_next.add(my_tail)

    best = 0
    for dx, dy in DIRECTIONS.values():
        nxt = (start[0] + dx, start[1] + dy)
        if not _in_bounds(nxt, width, height):
            continue
        if nxt in blocked_next or nxt in danger:
            continue
        space = _flood_fill(nxt, blocked_next, width, height, limit=width * height)
        if space > best:
            best = space
    return best


def _food_race_score(
    start: Point,
    foods: List[Point],
    enemy_dist: Dict[Point, int],
    health: int,
    my_length: int,
    enemies: List[Dict],
) -> float:
    """Score nearby food by whether we can reach it before dangerous enemies."""
    best = 0.0
    nearest_enemy_len = max((s["length"] for s in enemies), default=0)
    for food in foods:
        my_d = _manhattan(start, food)
        enemy_d = enemy_dist.get(food, _BIG)
        if my_d < enemy_d:
            value = 80.0 / max(my_d, 1)
        elif my_d == enemy_d and my_length > nearest_enemy_len:
            value = 35.0 / max(my_d, 1)
        elif health < STARVING_THRESHOLD:
            value = 8.0 / max(my_d, 1)
        else:
            value = -45.0 / max(my_d, 1)
        if value > best:
            best = value
    return best


def _contested_food_score(
    start: Point,
    foods: List[Point],
    enemy_dist: Dict[Point, int],
    health: int,
    my_length: int,
    enemies: List[Dict],
) -> float:
    """Prefer food that denies opponents growth; avoid losing races when healthy."""
    if not foods:
        return 0.0

    strongest_enemy = max((s["length"] for s in enemies), default=0)
    score = 0.0
    for food in foods:
        my_d = _manhattan(start, food)
        if my_d > 5:
            continue
        enemy_d = enemy_dist.get(food, _BIG)
        urgency = max(0, 6 - my_d)
        if my_d < enemy_d:
            score += urgency * (10 if health >= HUNGRY_THRESHOLD else 16)
        elif my_d == enemy_d and my_length > strongest_enemy:
            score += urgency * 7
        elif health >= HUNGRY_THRESHOLD:
            score -= urgency * 12
    return score


def _flood_fill(start: Point, occupied: Set[Point], width: int, height: int, limit: int) -> int:
    """Count open cells reachable from ``start`` (capped at ``limit``).

    Used to avoid moves that would seal us into a small pocket.
    """
    seen: Set[Point] = {start}
    stack: List[Point] = [start]
    count = 0
    while stack:
        x, y = stack.pop()
        count += 1
        if count >= limit:
            break
        for dx, dy in DIRECTIONS.values():
            nbr = (x + dx, y + dy)
            if nbr in seen:
                continue
            if not _in_bounds(nbr, width, height):
                continue
            if nbr in occupied:
                continue
            seen.add(nbr)
            stack.append(nbr)
    return count


def _in_bounds(p: Point, width: int, height: int) -> bool:
    return 0 <= p[0] < width and 0 <= p[1] < height


def _manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _distance_to_center(p: Point, center: Tuple[float, float]) -> float:
    return abs(p[0] - center[0]) + abs(p[1] - center[1])


# --- Embedded model features -------------------------------------------------

_BIG = 10_000
_NEIGHBORS = ((0, 1), (0, -1), (-1, 0), (1, 0))


def _bfs_dist(sources, blocked, width, height):
    """Shortest free-cell distances from seed cells."""
    dist = {}
    dq = deque()
    for source in sources:
        if source not in dist:
            dist[source] = 0
            dq.append(source)
    while dq:
        x, y = dq.popleft()
        d = dist[(x, y)]
        for dx, dy in _NEIGHBORS:
            nb = (x + dx, y + dy)
            if 0 <= nb[0] < width and 0 <= nb[1] < height and nb not in blocked and nb not in dist:
                dist[nb] = d + 1
                dq.append(nb)
    return dist


def _candidate_features(state: Dict, move: str) -> Dict[str, float]:
    """Feature vector for playing ``move`` from ``state``. Assumes ``move`` is legal."""
    board = state["board"]
    you = state["you"]
    width, height = board["width"], board["height"]
    head = (you["head"]["x"], you["head"]["y"])
    my_length = you["length"]
    health = you["health"]

    dx, dy = DIRECTIONS[move]
    nxt = (head[0] + dx, head[1] + dy)

    foods = [(f["x"], f["y"]) for f in board["food"]]
    occupied = _blocked_cells_after_tail_move(board["snakes"], you["id"], foods)
    danger = _head_to_head_cells(board["snakes"], you["id"], my_length)
    enemies = [s for s in board["snakes"] if s["id"] != you["id"]]
    enemy_heads = [(s["head"]["x"], s["head"]["y"]) for s in enemies]
    bigger_heads = [(s["head"]["x"], s["head"]["y"]) for s in enemies if s["length"] >= my_length]

    # Voronoi control: cells we reach strictly before any enemy.
    my_dist = _bfs_dist([nxt], occupied, width, height)
    enemy_blocked = _occupied_cells(board["snakes"])
    enemy_dist = _bfs_dist(enemy_heads, enemy_blocked, width, height) if enemy_heads else {}
    voronoi = sum(1 for cell, md in my_dist.items() if md < enemy_dist.get(cell, _BIG))

    # Tail reachability is a useful anti-self-trap signal.
    my_tail = (you["body"][-1]["x"], you["body"][-1]["y"])
    reach = _bfs_dist([nxt], occupied - {my_tail}, width, height)
    reaches_tail = 1.0 if my_tail in reach else 0.0

    escape = sum(
        1
        for ddx, ddy in _NEIGHBORS
        if _in_bounds((nxt[0] + ddx, nxt[1] + ddy), width, height)
        and (nxt[0] + ddx, nxt[1] + ddy) not in occupied
    )

    nearest_now = min((_manhattan(head, f) for f in foods), default=_BIG)
    nearest_next = min((_manhattan(nxt, f) for f in foods), default=_BIG)
    hungry = health < HUNGRY_THRESHOLD

    return {
        "space_capped": float(_flood_fill(nxt, occupied, width, height, limit=my_length + 1)),
        "open_space": float(_flood_fill(nxt, occupied, width, height, limit=width * height)),
        "voronoi": float(voronoi),
        "reaches_tail": reaches_tail,
        "escape": float(escape),
        "h2h_danger": 1.0 if nxt in danger else 0.0,
        "near_bigger_head": float(min((_manhattan(nxt, h) for h in bigger_heads), default=width + height)),
        "near_enemy_head": float(min((_manhattan(nxt, h) for h in enemy_heads), default=width + height)),
        "wall_dist": float(min(nxt[0], width - 1 - nxt[0], nxt[1], height - 1 - nxt[1])),
        "food_score": float((width + height - nearest_next) * 2) if hungry and foods else 0.0,
        "food_delta": float(nearest_now - nearest_next) if foods else 0.0,
        "is_food": 1.0 if nxt in foods else 0.0,
        "dist_to_center": abs(nxt[0] - (width - 1) / 2) + abs(nxt[1] - (height - 1) / 2),
    }


# --- Model -----------------------------------------------------
# Embedded standardized linear model.

_MODEL: Dict = {
    "feature_names": [
        "space_capped",
        "open_space",
        "voronoi",
        "reaches_tail",
        "escape",
        "h2h_danger",
        "near_bigger_head",
        "near_enemy_head",
        "wall_dist",
        "food_score",
        "food_delta",
        "is_food",
        "dist_to_center",
    ],
    "mean": [
        7.357954545454546,
        100.9034090909091,
        48.26988636363637,
        0.9943181818181818,
        2.4431818181818183,
        0.04261363636363636,
        9.673295454545455,
        4.676136363636363,
        1.625,
        0.8920454545454546,
        0.14772727272727273,
        0.036931818181818184,
        5.056818181818182,
    ],
    "std": [
        3.5995966185276513,
        22.80542174802676,
        31.41119158524981,
        0.07516338951888041,
        0.6235520417417705,
        0.20198444088469822,
        7.9675173248507924,
        2.2532045017839604,
        1.3552297691803878,
        5.861056404757769,
        0.9449599886584031,
        0.18859442989548575,
        2.34451950177747,
    ],
    "coef": [
        0.00010539398521136327,
        -1.6778512168946185,
        80.89420182766183,
        9.793855564450467,
        0.7884630868036275,
        -11.025170822665032,
        -0.7981723553489,
        0.5410534990053248,
        1.5629078731518526,
        7.582325762611304,
        0.12463070008097832,
        0.21036618806863483,
        1.836259515524985,
    ],
    "intercept": 0.0,
    "top1_accuracy": 0.9928571428571429,
}


def choose_move_model(game_state: Dict) -> Optional[str]:
    """Score each legal move with the trained model; return the best.

    Returns ``None`` (so the caller falls back to the heuristic) if the model
    isn't available or the snake is trapped with no legal move.
    """
    legal = _legal_moves(game_state)
    if not legal:
        return None

    best_move, best_score = None, float("-inf")
    for move in legal:
        score = _model_score(game_state, move)
        if score > best_score:
            best_score, best_move = score, move
    return best_move


def _model_score(game_state: Dict, move: str) -> float:
    names = _MODEL["feature_names"]
    mean = _MODEL["mean"]
    std = _MODEL["std"]
    coef = _MODEL["coef"]
    score = float(_MODEL["intercept"])
    feats = _candidate_features(game_state, move)
    for i, name in enumerate(names):
        z = (feats.get(name, 0.0) - mean[i]) / std[i] if std[i] else 0.0
        score += coef[i] * z
    return score


def _legal_moves(game_state: Dict) -> List[str]:
    board = game_state["board"]
    width, height = board["width"], board["height"]
    head = (game_state["you"]["head"]["x"], game_state["you"]["head"]["y"])
    foods = [(f["x"], f["y"]) for f in board["food"]]
    occupied = _blocked_cells_after_tail_move(board["snakes"], game_state["you"]["id"], foods)
    return [
        move
        for move, (dx, dy) in DIRECTIONS.items()
        if _in_bounds((head[0] + dx, head[1] + dy), width, height)
        and (head[0] + dx, head[1] + dy) not in occupied
    ]
