import random
import math
import copy
import matplotlib.pyplot as plt
from collections import defaultdict
import sys
import json
import os
from typing import List, Dict, Any, Tuple

DEFAULT_SERVICE_TIME_HOURS = 0.5
FLOAT_EPSILON = sys.float_info.epsilon
PLOT_YLIM_MIN_DIFF = 1e-6

class ProblemDataGA:
    """ Stocheaza si pre-proceseaza datele de intrare VRPPD pentru GA."""
    def __init__(self, full_dataset: Dict[str, Any], case_study_data: Dict[str, Any], service_time=DEFAULT_SERVICE_TIME_HOURS):
        self.case_study_name = case_study_data.get("name", "Studiu_Necunoscut")
        self.case_study = case_study_data
        self.service_time = service_time
        self.dist_table_full = full_dataset.get('driving_distances_km', {})
        self.locations_coords = full_dataset.get("locations_coordinates", {})
        print(f"Initializare date GA pentru: {self.case_study_name}")
        self._extract_data()
        self._prepare_tasks()
        self._validate_data()

    def _extract_data(self):
        """ Extrage comenzile si vehiculele specifice studiului de caz."""
        orders_list = self.case_study.get('client_orders', [])
        providers_list = self.case_study.get('transport_providers', [])
        self.orders = {o['no']: {'pickup': o['source'], 'delivery': o['destination'],
                                 'weight': float(o.get('weight_t', 0)),
                                 'volume': float(o.get('volume_m3', 0)) }
                       for o in orders_list}
        locs_in_study = set(self.case_study.get("locations", []))
        if not locs_in_study:
            locs_in_study = set(p['initial_location'] for p in providers_list)
            locs_in_study.update(o['source'] for o in orders_list)
            locs_in_study.update(o['destination'] for o in orders_list)
        self.locations = sorted(list(locs_in_study))
        self.vehicles = {p['no']: {'init_loc': p['initial_location'],
                                   'cap_weight': float(p.get('weight_capacity_t', 0)),
                                   'cap_volume': float(p.get('volume_capacity_m3', 0)),
                                   'cost_km': float(p.get('cost_EUR_km', 1.0)),
                                   'speed_km_h': float(p.get('speed_km_h', 50.0))}
                         for p in providers_list if p['initial_location'] in self.locations}
        print(f"  Locatii: {len(self.locations)}, Comenzi: {len(self.orders)}, Vehicule: {len(self.vehicles)}")
        if not self.orders: print("Avertisment: Nicio comanda.", file=sys.stderr)
        if not self.vehicles: print("Avertisment: Niciun vehicul.", file=sys.stderr)

    def _prepare_tasks(self):
        """ Creeaza lista de sarcini (task-uri) pickup/delivery."""
        self.tasks = []
        self.task_map = {}
        for o_id, order in self.orders.items():
            task_p = {'task_id': f'P{o_id}', 'order_id': o_id, 'type': 'pickup', 'location': order['pickup'], 'weight': order['weight'], 'volume': order['volume']}
            self.tasks.append(task_p); self.task_map[task_p['task_id']] = task_p
            task_d = {'task_id': f'D{o_id}', 'order_id': o_id, 'type': 'delivery', 'location': order['delivery'], 'weight': -order['weight'], 'volume': -order['volume']}
            self.tasks.append(task_d); self.task_map[task_d['task_id']] = task_d
        print(f"  Sarcini generate: {len(self.tasks)}")

    def _validate_data(self):
        """ Efectueaza validari de baza ale datelor."""
        error_found = False
        all_locations_defined = set(self.locations)
        for o_id, order in self.orders.items():
            if order['pickup'] not in all_locations_defined or order['delivery'] not in all_locations_defined:
                print(f"Eroare: Locatie comanda {o_id} invalida.", file=sys.stderr); error_found=True
        for v_id, vehicle in self.vehicles.items():
             if vehicle['init_loc'] not in all_locations_defined:
                 print(f"Eroare: Locatie initiala vehicul {v_id} invalida.", file=sys.stderr); error_found=True
        if self.locations_coords:
             for loc in self.locations:
                 if loc not in self.locations_coords:
                      print(f"Avertisment: Coordonate lipsa pentru '{loc}'.", file=sys.stderr)
        if error_found: raise ValueError("Date invalide detectate.")

    def get_distance(self, loc1_id, loc2_id):
        """ Obtine distanta intre doua locatii."""
        if loc1_id == loc2_id: return 0.0
        dist = self.dist_table_full.get(loc1_id, {}).get(loc2_id, self.dist_table_full.get(loc2_id, {}).get(loc1_id))
        if dist is None: return float('inf')
        return float(dist)

    def get_coords(self, loc_id):
        """ Obtine coordonatele (x, y) pentru o locatie data."""
        coords = self.locations_coords.get(loc_id)
        if coords and isinstance(coords, list) and len(coords) == 2: return tuple(coords)
        return None

def decode_chromosome(chromosome: List[str], problem_data: ProblemDataGA) -> Dict[Any, List[Dict]]:
    """ Decodifica un cromozom (permutare) in rute pentru vehicule."""
    n_vehicles = len(problem_data.vehicles)
    n_tasks = len(chromosome)
    if n_vehicles == 0: return {}
    tasks_per_vehicle = math.ceil(n_tasks / n_vehicles) if n_vehicles > 0 else n_tasks
    routes = defaultdict(list)
    vehicle_ids = list(problem_data.vehicles.keys())
    for i in range(n_vehicles):
        v_id = vehicle_ids[i]
        start_idx = i * tasks_per_vehicle
        end_idx = min((i + 1) * tasks_per_vehicle, n_tasks)
        route_task_ids = chromosome[start_idx:end_idx]
        vehicle_route = [problem_data.task_map[task_id] for task_id in route_task_ids if task_id in problem_data.task_map]
        if vehicle_route: routes[v_id] = vehicle_route
    return dict(routes)

def calculate_route_details(route: List[Dict], vehicle: Dict, problem_data: ProblemDataGA) -> Tuple[float, float, bool, List[str]]:
    """ Calculeaza detaliile (cost, durata, fezabilitate) pentru o ruta."""
    if not route: return 0.0, 0.0, True, []
    constraints_violated = []
    current_location = vehicle['init_loc']
    current_time, current_weight, current_volume = 0.0, 0.0, 0.0
    total_distance = 0.0
    picked_up_orders = set()
    for task in route:
        task_loc = task['location']
        order_id = task['order_id']
        task_type = task['type']
        distance = problem_data.get_distance(current_location, task_loc)
        if distance == float('inf'): return float('inf'), float('inf'), False, ['distance']
        speed = vehicle.get('speed_km_h', 50.0)
        travel_time = distance / speed if speed > 0 else float('inf')
        current_time += travel_time
        total_distance += distance
        if task_type == 'delivery' and order_id not in picked_up_orders:
            constraints_violated.append('precedence')
        current_time += problem_data.service_time
        if task_type == 'pickup':
             potential_weight = current_weight + task['weight']
             potential_volume = current_volume + task['volume']
             if potential_weight > vehicle['cap_weight'] or potential_volume > vehicle['cap_volume']:
                 constraints_violated.append('capacity')
             current_weight, current_volume = potential_weight, potential_volume
             picked_up_orders.add(order_id)
        elif task_type == 'delivery':
             if order_id in picked_up_orders:
                 current_weight += task['weight']; current_volume += task['volume']
    is_feasible = not bool(constraints_violated)
    route_cost = total_distance * vehicle['cost_km']
    return route_cost, current_time, is_feasible, list(set(constraints_violated))

def calculate_fitness(chromosome: List[str], problem_data: ProblemDataGA, penalty_weight: float = 10000.0) -> Tuple[float, Dict]:
    """ Calculeaza fitness-ul unui cromozom (cost total + penalizari)."""
    routes = decode_chromosome(chromosome, problem_data)
    total_cost, total_penalty = 0.0, 0.0
    all_constraints_violated = []
    processed_tasks = set(task['task_id'] for route in routes.values() for task in route)
    original_task_ids = set(problem_data.task_map.keys())
    if processed_tasks != original_task_ids:
         all_constraints_violated.append('assignment')
         total_penalty += penalty_weight * (len(original_task_ids - processed_tasks) + len(processed_tasks - original_task_ids))

    delivered_orders_global, picked_orders_global = set(), set()
    for v_id, route in routes.items():
        if v_id not in problem_data.vehicles: continue
        vehicle = problem_data.vehicles[v_id]
        cost_ruta, _, is_feasible, constr_ruta = calculate_route_details(route, vehicle, problem_data)
        total_cost += cost_ruta
        if not is_feasible:
            total_penalty += penalty_weight * len(constr_ruta)
            all_constraints_violated.extend(constr_ruta)
        for task in route:
            if task['type'] == 'delivery': delivered_orders_global.add(task['order_id'])
            elif task['type'] == 'pickup': picked_orders_global.add(task['order_id'])

    all_order_ids = set(problem_data.orders.keys())
    if delivered_orders_global != all_order_ids:
        total_penalty += penalty_weight * len(all_order_ids - delivered_orders_global)
        all_constraints_violated.append('completeness_delivery')

    fitness = total_cost + total_penalty
    fitness = max(fitness, 0.0)
    details = {'total_cost': total_cost, 'total_penalty': total_penalty,
               'fitness': fitness, 'violated_constraints': list(set(all_constraints_violated))}
    return fitness, details

def generate_initial_population(pop_size: int, tasks: List[Dict]) -> List[List[str]]:
    """ Genereaza populatia initiala (permutari ale ID-urilor sarcinilor)."""
    population = []
    task_ids = [task['task_id'] for task in tasks]
    if not task_ids: return []
    for _ in range(pop_size):
        chromosome = random.sample(task_ids, len(task_ids))
        population.append(chromosome)
    return population

def tournament_selection(population: List[List[str]], fitness_values: List[float], tournament_size: int = 3) -> List[str]:
    """ Selecteaza un individ folosind selectia turnir."""
    tsize = min(tournament_size, len(population))
    if tsize <= 0: return population[0][:] if population else []
    tournament_indices = random.sample(range(len(population)), tsize)
    best_idx = min(tournament_indices, key=lambda i: fitness_values[i])
    return population[best_idx][:]

def order_crossover(parent1: List[str], parent2: List[str]) -> Tuple[List[str], List[str]]:
    """ Realizeaza Order Crossover (OX1)."""
    size = len(parent1)
    child1, child2 = [-1]*size, [-1]*size
    start, end = sorted(random.sample(range(size), 2))
    child1[start:end+1] = parent1[start:end+1]
    child2[start:end+1] = parent2[start:end+1]
    p2_elements = [item for item in parent2 if item not in child1[start:end+1]]
    p1_elements = [item for item in parent1 if item not in child2[start:end+1]]
    current_pos, idx_p2 = (end + 1) % size, 0
    while idx_p2 < len(p2_elements):
        if child1[current_pos] == -1: child1[current_pos] = p2_elements[idx_p2]; idx_p2 += 1
        current_pos = (current_pos + 1) % size
    current_pos, idx_p1 = (end + 1) % size, 0
    while idx_p1 < len(p1_elements):
         if child2[current_pos] == -1: child2[current_pos] = p1_elements[idx_p1]; idx_p1 += 1
         current_pos = (current_pos + 1) % size
    return child1, child2

def swap_mutation(chromosome: List[str], mutation_rate: float = 0.02) -> List[str]:
    """ Aplica mutatie prin interschimbare."""
    mutated_chromosome = list(chromosome)
    size = len(mutated_chromosome)
    if size < 2: return mutated_chromosome
    for i in range(size):
        if random.random() < mutation_rate:
            j = random.randrange(size)
            max_tries = size
            while j == i and max_tries > 0: j = random.randrange(size); max_tries -= 1
            if i != j: mutated_chromosome[i], mutated_chromosome[j] = mutated_chromosome[j], mutated_chromosome[i]
    return mutated_chromosome

def genetic_algorithm(problem_data: ProblemDataGA, params: Dict) -> Tuple[List[str] | None, float, Dict, List[float], List[float], List[Dict]]:
    """ Implementarea algoritmului genetic standard pentru VRPPD, folosind parametri dati."""
    pop_size = params.get('POP_SIZE', 100)
    generations = params.get('GENERATIONS', 100)
    crossover_rate = params.get('CROSSOVER_RATE', 0.85)
    mutation_rate = params.get('MUTATION_RATE', 0.05)
    tournament_size = params.get('TOURNAMENT_SIZE', 5)
    penalty_weight = params.get('PENALTY_WEIGHT', 10000.0)

    if not problem_data.tasks:
        print("Eroare: Nu exista sarcini definite.", file=sys.stderr)
        return None, float('inf'), {}, [], [], []

    print(f"Pornire GA: Pop={pop_size}, Gen={generations}, CX={crossover_rate}, Mut={mutation_rate}, Tourn={tournament_size}, Pen={penalty_weight}")
    population = generate_initial_population(pop_size, problem_data.tasks)
    best_solution_so_far, best_fitness_so_far, best_details_so_far = None, float('inf'), {}
    best_fitness_history, avg_fitness_history, best_details_history = [], [], []

    for gen in range(generations):
        fitness_values, population_details = [], []
        total_fitness_gen = 0.0
        pop_count = len(population)
        if pop_count == 0: break

        for chromosome in population:
            fitness, details = calculate_fitness(chromosome, problem_data, penalty_weight)
            fitness_values.append(fitness)
            population_details.append(details)
            total_fitness_gen += fitness

        current_avg_fitness = total_fitness_gen / pop_count
        current_best_idx = min(range(pop_count), key=lambda i: fitness_values[i])
        current_best_fitness = fitness_values[current_best_idx]
        current_best_details = population_details[current_best_idx]

        if current_best_fitness < best_fitness_so_far:
            best_fitness_so_far = current_best_fitness
            best_solution_so_far = population[current_best_idx][:]
            best_details_so_far = current_best_details
            if (gen + 1) % (generations // 10 or 1) == 0 or gen == generations - 1:
                 print(f"  Gen {gen+1:>3}/{generations} - Best: {best_fitness_so_far:<10.2f} (Avg: {current_avg_fitness:.2f}) Cost: {best_details_so_far.get('total_cost', 0):.2f}, Pen: {best_details_so_far.get('total_penalty', 0):.2f}")

        best_fitness_history.append(best_fitness_so_far)
        avg_fitness_history.append(current_avg_fitness)
        best_details_history.append(copy.deepcopy(best_details_so_far))

        new_population = []
        if best_solution_so_far is not None: new_population.append(best_solution_so_far)

        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitness_values, tournament_size)
            parent2 = tournament_selection(population, fitness_values, tournament_size)
            if random.random() < crossover_rate: child1, child2 = order_crossover(parent1, parent2)
            else: child1, child2 = parent1[:], parent2[:]
            child1 = swap_mutation(child1, mutation_rate)
            child2 = swap_mutation(child2, mutation_rate)
            new_population.append(child1)
            if len(new_population) < pop_size: new_population.append(child2)
        population = new_population

    print(f"GA finalizat. Best Fitness final: {best_fitness_so_far:.2f}")
    return best_solution_so_far, best_fitness_so_far, best_details_so_far, best_fitness_history, avg_fitness_history, best_details_history

def plot_combined_fitness_history(results: Dict[str, Dict], case_name: str):
    """
    Plot the comparative history of the best fitness for multiple parameter sets.

    Args:
        results: Dictionary { 'Parameter Set Name': {'best_hist': [], ...}, ... }
        case_name: Name of the case study.
    """
    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    for param_set_name, result_data in results.items():
        best_history = result_data.get('best_hist')
        if best_history:
            generations = range(1, len(best_history) + 1)
            ax.plot(
                generations,
                best_history,
                marker='.',
                linestyle='-',
                markersize=3,
                label=f'Best Fitness - {param_set_name}'
            )

    ax.set_title(f"GA Best Fitness Evolution - {case_name}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness (Cost + Penalties)")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.7)
    plt.tight_layout()

    # Export figure
    os.makedirs("figuri", exist_ok=True)
    safe_case = case_name.replace(" ", "_").replace("/", "_")
    out_path = os.path.join("figuri", f"ga_best_fitness_{safe_case}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved fitness evolution figure to: {out_path}")

    plt.show()


def plot_combined_cost_history(results: Dict[str, Dict], case_name: str):
    """
    Plot the comparative history of the cost of the best solution for multiple parameter sets.

    Args:
        results: Dictionary { 'Parameter Set Name': {'details_hist': [], ...}, ... }
        case_name: Name of the case study.
    """
    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    for param_set_name, result_data in results.items():
        details_history = result_data.get('details_hist')
        if details_history:
            generations = range(1, len(details_history) + 1)
            costs = [d.get('total_cost', float('nan')) for d in details_history]
            valid_costs = [c for c in costs if not math.isnan(c)]
            if valid_costs:
                ax.plot(
                    generations,
                    costs,
                    marker='.',
                    linestyle='-',
                    markersize=3,
                    label=f'Cost (Best Solution) - {param_set_name}'
                )

    ax.set_title(f"GA Cost Evolution (Without Penalties) - {case_name}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Total Cost")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.7)
    ax.set_ylim(bottom=0)
    plt.tight_layout()

    # Export figure
    os.makedirs("figuri", exist_ok=True)
    safe_case = case_name.replace(" ", "_").replace("/", "_")
    out_path = os.path.join("figuri", f"ga_cost_evolution_{safe_case}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved cost evolution figure to: {out_path}")

    plt.show()

def plot_solution_routes(routes: Dict[Any, List[Dict]], problem_data: ProblemDataGA, title: str):
    """Generate a graphical visualization of routes with arrows and payload information."""
    if not problem_data.locations_coords:
        print("Route visualization skipped: missing coordinates.", file=sys.stderr)
        return
    if not routes:
        print("Route visualization skipped: no routes found.", file=sys.stderr)
        return

    print(f"Generating route visualization for: {title}")
    fig, ax = plt.subplots(figsize=(14, 9))
    num_vehicles = len(problem_data.vehicles)
    try:
        colors = plt.get_cmap('tab10', max(1, num_vehicles))
    except Exception:
        colors = plt.cm.get_cmap('tab10', max(1, num_vehicles))

    all_x, all_y = [], []
    plotted_labels = set()
    depot_coords = {}

    # Plot locations (depots and clients)
    depot_locs = set(v['init_loc'] for v in problem_data.vehicles.values())
    for loc_id in problem_data.locations:
        coords = problem_data.get_coords(loc_id)
        if coords:
            x, y = coords
            is_depot = loc_id in depot_locs
            marker = 's' if is_depot else 'o'
            size = 100 if is_depot else 60
            color = 'red' if is_depot else 'blue'
            label = f'Depot ({loc_id})' if is_depot else None

            coord_tuple = tuple(coords)
            if is_depot:
                if coord_tuple not in depot_coords:
                    ax.scatter(x, y, c=color, marker=marker, s=size, zorder=5, label=label)
                    depot_coords[coord_tuple] = loc_id
                else:
                    ax.scatter(x, y, c=color, marker=marker, s=size, zorder=5)
            else:
                ax.scatter(x, y, c=color, marker=marker, s=size, zorder=5)

            label_pos = (round(x, 1), round(y, 1))
            if label_pos not in plotted_labels:
                ax.text(x + 0.3, y + 0.3, loc_id, fontsize=8, zorder=6)
                plotted_labels.add(label_pos)

            all_x.append(x)
            all_y.append(y)

    # Plot routes with arrows and payload labels
    plotted_vehicle_labels = set()
    for i, (v_id, route_tasks) in enumerate(routes.items()):
        if not route_tasks:
            continue
        vehicle_data = problem_data.vehicles[v_id]
        start_loc = vehicle_data['init_loc']
        route_loc_ids = [start_loc] + [task['location'] for task in route_tasks]

        route_coords = []
        valid_route_plot = True
        for loc_id in route_loc_ids:
            coords = problem_data.get_coords(loc_id)
            if coords:
                route_coords.append(coords)
            else:
                valid_route_plot = False
                break
        if not valid_route_plot or len(route_coords) < 2:
            continue

        on_board_orders = set()
        color = colors(i % colors.N)

        for j in range(len(route_coords) - 1):
            u_coords, v_coords = route_coords[j], route_coords[j + 1]
            x, y = u_coords
            dx, dy = v_coords[0] - x, v_coords[1] - y

            current_segment_payload = list(on_board_orders)

            if j > 0:
                task_at_u = route_tasks[j - 1]
                if task_at_u['type'] == 'pickup':
                    on_board_orders.add(task_at_u['order_id'])
                elif task_at_u['type'] == 'delivery':
                    on_board_orders.discard(task_at_u['order_id'])

            if abs(dx) > FLOAT_EPSILON or abs(dy) > FLOAT_EPSILON:
                ax.arrow(
                    x, y, dx, dy,
                    head_width=2.0,
                    head_length=3.0,
                    fc=color,
                    ec=color,
                    length_includes_head=True,
                    zorder=3,
                    alpha=0.7
                )

            if current_segment_payload:
                mid_x, mid_y = x + dx * 0.5, y + dy * 0.5
                norm = math.hypot(dx, dy)
                offset_scale = 1.8
                if norm > FLOAT_EPSILON:
                    perp_dx = -dy / norm * offset_scale
                    perp_dy = dx / norm * offset_scale
                else:
                    perp_dx = offset_scale
                    perp_dy = 0
                label_text = ",".join(map(str, sorted(current_segment_payload)))
                ax.text(
                    mid_x + perp_dx,
                    mid_y + perp_dy,
                    f'[{label_text}]',
                    color=color,
                    fontsize=6,
                    ha='center',
                    va='center',
                    zorder=4,
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.6, ec='none')
                )

        route_label = f'Vehicle {v_id}'
        if route_label not in plotted_vehicle_labels:
            ax.plot([], [], color=color, label=route_label)
            plotted_vehicle_labels.add(route_label)

    ax.set_title(title)
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")

    if all_x and all_y:
        margin_x = (max(all_x) - min(all_x)) * 0.1 + 2.0
        margin_y = (max(all_y) - min(all_y)) * 0.1 + 2.0
        ax.set_xlim(min(all_x) - margin_x, max(all_x) + margin_x)
        ax.set_ylim(min(all_y) - margin_y, max(all_y) + margin_y)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize='small')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.axis('equal')
    fig.tight_layout()

    # Export figure
    os.makedirs("figuri", exist_ok=True)
    safe_case = problem_data.case_study_name.replace(" ", "_").replace("/", "_")
    safe_title = title.replace(" ", "_").replace("/", "_")
    out_path = os.path.join("figuri", f"ga_routes_{safe_case}_{safe_title}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved routes figure to: {out_path}")

    plt.show()

if __name__ == "__main__":
    JSON_FILE_PATH = '../../datasets/dataset.json'

    param_sets = {
        "Set Initial": {
            'POP_SIZE': 100, 'GENERATIONS': 2000, 'CROSSOVER_RATE': 0.85,
            'MUTATION_RATE': 0.06, 'TOURNAMENT_SIZE': 5, 'PENALTY_WEIGHT': 20000.0
        },
        "Set A (Explorare+)": {
            'POP_SIZE': 150, 'GENERATIONS': 2000, 'CROSSOVER_RATE': 0.80,
            'MUTATION_RATE': 0.15, 'TOURNAMENT_SIZE': 4, 'PENALTY_WEIGHT': 15000.0
        },
        "Set B (Scala+)": {
            'POP_SIZE': 200, 'GENERATIONS': 2000, 'CROSSOVER_RATE': 0.85,
            'MUTATION_RATE': 0.10, 'TOURNAMENT_SIZE': 5, 'PENALTY_WEIGHT': 20000.0
        },
        "Set C (Balans Diferit)": {
            'POP_SIZE': 100, 'GENERATIONS': 2000, 'CROSSOVER_RATE': 0.75,
            'MUTATION_RATE': 0.12, 'TOURNAMENT_SIZE': 3, 'PENALTY_WEIGHT': 10000.0
        }
    }

    print("-" * 60)
    print("Algoritm Genetic pentru VRPPD")
    print(f"- Dataset: {JSON_FILE_PATH}")
    print(f"- Seturi Parametri Testate: {list(param_sets.keys())}")
    print("-" * 60)

    try:
        print(f"Incarcare dataset din {JSON_FILE_PATH}...")
        if not os.path.exists(JSON_FILE_PATH):
             raise FileNotFoundError(f"Fisierul dataset '{JSON_FILE_PATH}' nu a fost gasit.")
        with open(JSON_FILE_PATH, 'r', encoding='utf-8') as f:
            full_dataset = json.load(f)
        print("Dataset incarcat.")
        case_studies = full_dataset.get("case_studies", [])
        if not case_studies: raise ValueError("Nu s-au gasit studii de caz.")

        for case_data in case_studies:
            case_name = case_data.get("name")
            if not case_name: continue

            print(f"\n{'='*15} PROCESARE STUDIU DE CAZ: {case_name} {'='*15}")
            results_per_set = {}

            try:
                problem_data = ProblemDataGA(full_dataset, case_data)

                for set_name, params in param_sets.items():
                    print(f"\n Rulare cu Parametri: {set_name}")
                    best_chromo, best_fit, best_det, best_hist, avg_hist, details_hist = genetic_algorithm(
                        problem_data, params=params
                    )
                    results_per_set[set_name] = {
                        'best_chromo': best_chromo,
                        'best_fit': best_fit,
                        'best_det': best_det,
                        'best_hist': best_hist,
                        'avg_hist': avg_hist,
                        'details_hist': details_hist
                    }

                print(f"\nSumar rezultate pentru: {case_name}")
                for set_name, res in results_per_set.items():
                    print(f"  {set_name}: Best Fitness={res['best_fit']:.2f}, Cost={res['best_det'].get('total_cost','N/A'):.2f}, Penalizare={res['best_det'].get('total_penalty','N/A'):.2f}, Violari={res['best_det'].get('violated_constraints','Niciuna')}")

                print("\nGenerare grafice comparative")
                plot_combined_fitness_history(results_per_set, case_name)
                plot_combined_cost_history(results_per_set, case_name)

                print("\nGenerating route plots per parameter set")
                for set_name, res in results_per_set.items():
                    if res['best_chromo']:
                        final_routes = decode_chromosome(res['best_chromo'], problem_data)
                        plot_solution_routes(final_routes, problem_data, f"GA Solution {set_name} - {case_name}")
                    else:
                        print(f"  No valid solution found for {set_name} for route plotting.")

            except (ValueError, KeyError) as e_case:
                 print(f"\nEroare la procesarea '{case_name}': {e_case}.", file=sys.stderr)
            except Exception as e_case_general:
                 print(f"\nEroare neasteptata la procesarea '{case_name}':", file=sys.stderr)
                 import traceback; traceback.print_exc(); print("Se continua")

        print(f"\n{'='*15} Procesare Toate Studiile Finalizata {'='*15}")

    except FileNotFoundError as fnf: print(f"\nEroare: {fnf}", file=sys.stderr)
    except json.JSONDecodeError: print(f"\nEroare: Fisierul '{JSON_FILE_PATH}' nu este JSON valid.", file=sys.stderr)
    except ValueError as ve: print(f"\nEroare: {ve}", file=sys.stderr)
    except Exception as e:
        print(f"\nEroare neasteptata:", file=sys.stderr)
        import traceback; traceback.print_exc()