import json
import math
import os
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple

import matplotlib.pyplot as plt
import dimod
import hybrid

CONFIG = {
    "DATASET_FILE_PATH": "E:\\QuantumVRP\\datasets\\dataset.json",
    "OUTPUT_DIR": "E:\\QuantumVRP\\matrix\\samples\\autotuned_results",
    "CASE_STUDY_NAME": "Larger Complexity",

    "TUNING_PARAMS": {
        "MAX_ITERATIONS": 8,  # Numarul maxim de incercari de ajustare daca nu se ajunge la convergenta
        "INCREASE_FACTOR": 1.8,  # Cat de mult sa creasca ponderile (1.8 = +80%)
        "DECREASE_FACTOR": 0.95,  # Cat de mult sa scada ponderile (0.95 = -5%)
    },

    "INITIAL_QUBO_WEIGHTS": {
        'w0': 1.0,  # Cost Obiectiv
        'w1_visit': 1000.0,  # Vizitare Unica Client
        'w2_flow': 1000.0,  # Conservare Flux / Continuitate Rute
        'w3_capacity': 1500.0,  # Capacitate Vehicul
        'w4_precedence': 1200.0,  # Precedenta Pick-up -> Delivery
        'w5_deadline': 1000.0,  # Deadline Livrare
        'w6_depot': 1000.0,  # Fortare Plecare/Sosire Depozit
    },

    "PROBLEM_PARAMS": {
        'rho': 1.0,
        'avg_speed_kmh': 50.0,
        'service_time': 0.5,
    },
    "SOLVER_PARAMS": {
        "max_iter": 20,
        "num_reads_refine": 20,
    }
}

HOURS_PER_DAY = 24.0
FLOAT_EPSILON = sys.float_info.epsilon
B_SLACK_DEADLINE_FIXED = 3

class ProblemData:
    def __init__(self, dataset: Dict[str, Any], case_study_name: str, params: Dict[str, Any]):
        self.case_study_name = case_study_name
        self.params = params
        self.avg_speed_kmh = params.get('avg_speed_kmh', 50.0)
        self.service_time = params.get('service_time', 0.5)
        self.case_study = next((s for s in dataset.get("case_studies", []) if s.get("name") == case_study_name), None)
        if self.case_study is None: raise ValueError(f"Studiul de caz '{case_study_name}' nu a fost gasit.")
        self.locations_coords = dataset.get("locations_coordinates", {})
        self._extract_data()
        self._calculate_locations()
        self._calculate_distances_times(dataset.get('driving_distances_km', {}))

    def _extract_data(self):
        """ Extrage comenzile si vehiculele din datele studiului de caz."""
        orders_list = self.case_study.get('client_orders', [])
        providers_list = self.case_study.get('transport_providers', [])
        self.orders = {o['no']: {'pickup': o['source'], 'delivery': o['destination'],
                                 'deadline_hours': float(o.get('delivery_interval_days', 99)) * HOURS_PER_DAY,
                                 'weight': float(o.get('weight_t', 0)),
                                 'volume': float(o.get('volume_m3', 0))}
                       for o in orders_list}

        self.vehicles = {p['no']: {'init_loc': p['initial_location'],
                                   'cap_weight': float(p.get('weight_capacity_t', 0)),
                                   'cap_volume': float(p.get('volume_capacity_m3', 0)),
                                   'cost_km': float(p.get('cost_EUR_km', 1.0))}
                         for p in providers_list}

    def _calculate_locations(self):
        locs = set(self.case_study.get("locations", []))
        self.locations = sorted(list(locs))
        self.client_locations = {o['pickup'] for o in self.orders.values()} | {o['delivery'] for o in
                                                                               self.orders.values()}
        self.depot_locations = {v['init_loc'] for v in self.vehicles.values()}

    def _calculate_distances_times(self, dist_table_full: Dict):
        self.dist, self.time_uv = {}, {}
        for u in self.locations:
            for v in self.locations:
                if u == v:
                    self.dist[(u, v)], self.time_uv[(u, v)] = 0.0, 0.0
                else:
                    dd = dist_table_full.get(u, {}).get(v, dist_table_full.get(v, {}).get(u))
                    self.dist[(u, v)] = float('inf') if dd is None else float(dd)
                    self.time_uv[(u, v)] = self.dist[(u, v)] / self.avg_speed_kmh

    def get_max_deadline_hours(self) -> float:
        return max((o.get('deadline_hours', 0.0) for o in self.orders.values()), default=0.0)

    def get_max_vehicle_capacity(self) -> float:
        return max((v.get('cap_weight', 0.0) for v in self.vehicles.values()), default=0.0)

    def get_coords(self, loc_id: str) -> Tuple[float, float] | None:
        return tuple(self.locations_coords[loc_id]) if loc_id in self.locations_coords else None

class VariableIndices:
    def __init__(self, data: ProblemData, rho: float):
        self.data, self.rho = data, max(rho, FLOAT_EPSILON)
        self.idx_count = 0
        self.x_idx, self.t_idx, self.lw_idx, self.slack_deadline_idx, self.slack_cap_idx = {}, {}, {}, {}, {}
        self._calculate_bits()
        self._create_indices()

    def _calculate_bits(self):
        """ Calculeaza dinamic numarul de biti necesari."""
        max_deadline = self.data.get_max_deadline_hours()
        max_T_estimate = max_deadline + HOURS_PER_DAY * 2
        self.B_T = math.ceil(math.log2(max_T_estimate + 1)) if max_T_estimate > 0 else 1

        max_cap = self.data.get_max_vehicle_capacity()
        self.B_L = math.ceil(math.log2(max_cap + 1)) if max_cap > 0 else 1

        self.B_SLACK_DEADLINE = B_SLACK_DEADLINE_FIXED

        self.bits_needed_cap_slack: Dict[Any, int] = {}
        for k, vehicle in self.data.vehicles.items():
            vehicle_capacity = vehicle.get('cap_weight', 0)
            scaled_cap = math.floor(vehicle_capacity / self.rho)
            bits_needed = max(1, math.ceil(math.log2(scaled_cap + 1))) if scaled_cap > 0 else 1
            self.bits_needed_cap_slack[k] = bits_needed

    def _create_indices(self):
        """ Genereaza indici numerici unici pentru variabilele QUBO."""
        # 1. Rutare: x(k, u, v)
        for k in self.data.vehicles:
            for u in self.data.locations:
                for v in self.data.locations:
                    if u != v: self.x_idx[(k, u, v)] = self.idx_count; self.idx_count += 1
        # 2. Timp: T(loc, bit)
        for i in self.data.locations:
            for b in range(self.B_T): self.t_idx[(i, b)] = self.idx_count; self.idx_count += 1
        # 3. Incarcatura: Lw(k, loc, bit)
        for k in self.data.vehicles:
            for i in self.data.locations:
                for b in range(self.B_L): self.lw_idx[(k, i, b)] = self.idx_count; self.idx_count += 1
        # 4. Slack Deadline: Slack_d(order, bit)
        for r in self.data.orders:
            for b in range(self.B_SLACK_DEADLINE): self.slack_deadline_idx[(r, b)] = self.idx_count; self.idx_count += 1
        # 5. Slack Capacitate: Slack_c(k, loc, bit)
        for k in self.data.vehicles:
            bits_needed = self.bits_needed_cap_slack[k]
            for i in self.data.locations:
                for b in range(bits_needed): self.slack_cap_idx[(k, i, b)] = self.idx_count; self.idx_count += 1

class QUBOBuilder:
    """ Construieste matricea QUBO pentru VRPPD pe baza datelor si indicilor."""
    def __init__(self, data: ProblemData, indices: VariableIndices, weights: Dict[str, float], params: Dict[str, Any]):
        self.data = data
        self.indices = indices
        self.weights = weights
        self.rho = params.get('rho', 1.0)
        self.Q = defaultdict(float)

    def build(self) -> defaultdict:
        """ Ruleaza pasii de constructie si returneaza matricea QUBO."""
        self._add_cost_objective()
        self._add_visit_constraints()
        self._add_flow_constraints()
        self._add_capacity_constraints()
        self._add_precedence_constraints()
        self._add_time_window_constraints()
        return self.Q

    def _add_cost_objective(self):
        """ Adauga termenul de cost (w0)."""
        w = self.weights.get('w0', 1.0)
        for (k, u, v), iVar in self.indices.x_idx.items():
            cost_km = self.data.vehicles.get(k, {}).get('cost_km', 1.0)
            distance = self.data.dist.get((u, v), 0.0)
            _add_to_Q(self.Q, iVar, iVar, w * cost_km * distance)

    def _add_visit_constraints(self):
        """ Adauga penalizarea pentru vizitarea unica a clientilor (w1)."""
        w = self.weights.get('w1', 1000.0)
        for j in self.data.client_locations:
            incoming_vars = [idx for (vk, u, vj), idx in self.indices.x_idx.items() if vj == j]
            if not incoming_vars: continue
            _enforce_sum_equals_one(self.Q, incoming_vars, w)

    def _add_flow_constraints(self):
        """ Adauga penalizarea pentru conservarea fluxului (w2)."""
        w = self.weights.get('w2', 1000.0)
        nodes_with_flow = self.data.client_locations
        for k in self.data.vehicles:
            for j in nodes_with_flow:
                in_vars = [idx for (vk, u, vj), idx in self.indices.x_idx.items() if vk == k and vj == j]
                out_vars = [idx for (vk, uj, v), idx in self.indices.x_idx.items() if vk == k and uj == j]
                if in_vars or out_vars:
                    _enforce_flow_conservation(self.Q, in_vars, out_vars, w)

    def _add_capacity_constraints(self):
        """ Adauga penalizarea pentru capacitate (w3)."""
        w = self.weights.get('w3', 1000.0)
        w_load_track = w
        w_cap_limit = w * (self.rho**2)
        # 1. Urmarire Incarcatura
        for k in self.data.vehicles:
            for u in self.data.locations:
                for v in self.data.locations:
                    if u != v: _add_load_flow_constraint(self.Q, self.indices, k, u, v, w_load_track)
        # 2. Limita Capacitate cu Slack
        for k, vehicle in self.data.vehicles.items():
            cap_k = vehicle['cap_weight']
            scaled_cap_target = math.floor(cap_k / self.rho)
            bits_needed_slack = self.indices.bits_needed_cap_slack[k]
            for i in self.data.locations:
                terms_list = []
                for b in range(self.indices.B_L):
                    if (k, i, b) in self.indices.lw_idx: terms_list.append((self.indices.lw_idx[(k, i, b)], 2.0**b))
                for b in range(bits_needed_slack):
                    if (k, i, b) in self.indices.slack_cap_idx: terms_list.append((self.indices.slack_cap_idx[(k, i, b)], 2.0**b))
                if not terms_list: continue
                # Penalizare: w * ( sum(terms) - target )^2
                target = scaled_cap_target
                for p1, (iVar1, c1) in enumerate(terms_list):
                    _add_to_Q(self.Q, iVar1, iVar1, w_cap_limit * (c1**2 - 2 * target * c1))
                for p1, (iVar1, c1) in enumerate(terms_list):
                     for p2 in range(p1 + 1, len(terms_list)): _add_to_Q(self.Q, iVar1, terms_list[p2][0], w_cap_limit * 2 * c1 * terms_list[p2][1])

    def _add_precedence_constraints(self):
        """ Adauga penalizarea pentru precedenta P->D (w4)."""
        w = self.weights.get('w4', 1000.0)
        B_T = self.indices.B_T
        service_time = self.data.service_time
        for r, order in self.data.orders.items():
            p_loc, d_loc = order['pickup'], order['delivery']
            if p_loc not in self.data.locations or d_loc not in self.data.locations: continue
            vars_Tp = [(self.indices.t_idx[(p_loc, b)], 2.0**b) for b in range(B_T) if (p_loc, b) in self.indices.t_idx]
            vars_Td = [(self.indices.t_idx[(d_loc, b)], 2.0**b) for b in range(B_T) if (d_loc, b) in self.indices.t_idx]
            if not vars_Tp or not vars_Td: continue
            min_travel_time = self.data.time_uv.get((p_loc, d_loc), float('inf'))
            if min_travel_time == float('inf'): continue
            min_required_time = service_time + min_travel_time
            # Penalizare: w * (Tp + S - Td)^2, unde S=min_required_time
            # A=Tp, D=Td, S=min_required_time
            for iPos, (iVar, c) in enumerate(vars_Tp): # A^2
                _add_to_Q(self.Q, iVar, iVar, w * (c**2))
                for jPos in range(iPos + 1, len(vars_Tp)): _add_to_Q(self.Q, iVar, vars_Tp[jPos][0], w * 2 * c * vars_Tp[jPos][1])
            for iPos, (iVar, c) in enumerate(vars_Td): # D^2
                _add_to_Q(self.Q, iVar, iVar, w * (c**2))
                for jPos in range(iPos + 1, len(vars_Td)): _add_to_Q(self.Q, iVar, vars_Td[jPos][0], w * 2 * c * vars_Td[jPos][1])
            for iVar_p, c_p in vars_Tp: # -2AD si +2AS
                for iVar_d, c_d in vars_Td: _add_to_Q(self.Q, iVar_p, iVar_d, w * (-2) * c_p * c_d)
                _add_to_Q(self.Q, iVar_p, iVar_p, w * 2 * min_required_time * c_p)
            for iVar_d, c_d in vars_Td: # -2SD
                _add_to_Q(self.Q, iVar_d, iVar_d, w * (-2) * min_required_time * c_d)

    def _add_time_window_constraints(self):
        """ Adauga penalizarea pentru deadline livrare (w5)."""
        w = self.weights.get('w5', 1000.0)
        B_T = self.indices.B_T
        B_SLACK_DEAD = self.indices.B_SLACK_DEADLINE
        for r, order in self.data.orders.items():
            d_loc = order['delivery']
            deadline_target = order['deadline_hours']
            if d_loc not in self.data.locations: continue
            vars_Td = [(self.indices.t_idx[(d_loc, b)], 2.0**b) for b in range(B_T) if (d_loc, b) in self.indices.t_idx]
            vars_Slack_d = [(self.indices.slack_deadline_idx[(r, b)], 2.0**b) for b in range(B_SLACK_DEAD) if (r, b) in self.indices.slack_deadline_idx]
            if not vars_Td or not vars_Slack_d: continue
            # Penalizare: w * (Td + Slack_d - deadline_target)^2
            terms_list = vars_Td + vars_Slack_d
            target = deadline_target
            for p1, (iVar1, c1) in enumerate(terms_list):
                 _add_to_Q(self.Q, iVar1, iVar1, w * (c1**2 - 2 * target * c1))
            for p1, (iVar1, c1) in enumerate(terms_list):
                 for p2 in range(p1 + 1, len(terms_list)): _add_to_Q(self.Q, iVar1, terms_list[p2][0], w * 2 * c1 * terms_list[p2][1])

def _add_to_Q(Q: defaultdict, i: int, j: int, val: float):
    """ Adauga o valoare la matricea QUBO Q (simetrica, i <= j)."""
    if i > j: i, j = j, i
    if abs(val) > FLOAT_EPSILON: Q[(i, j)] += val

def _enforce_sum_equals_one(Q: defaultdict, vars_list: List[int], weight: float):
    """ Impune constrangerea sum(vars) = 1 via penalizarea w*(sum(vars) - 1)^2."""
    if not vars_list: return
    for iVar in vars_list:
        _add_to_Q(Q, iVar, iVar, -weight) # -w*x_i
    for iPos in range(len(vars_list)):
        for jPos in range(iPos + 1, len(vars_list)):
            _add_to_Q(Q, vars_list[iPos], vars_list[jPos], 2 * weight) # +2w*x_i*x_j

def _enforce_flow_conservation(Q: defaultdict, in_vars: List[int], out_vars: List[int], weight: float):
    """ Impune conservarea fluxului via penalizarea w*(sum(in) - sum(out))^2."""
    # Termeni (sum(in))^2
    for iPos, iVar in enumerate(in_vars):
        _add_to_Q(Q, iVar, iVar, weight)
        for jPos in range(iPos + 1, len(in_vars)): _add_to_Q(Q, iVar, in_vars[jPos], 2 * weight)
    # Termeni (sum(out))^2
    for iPos, iVar in enumerate(out_vars):
        _add_to_Q(Q, iVar, iVar, weight)
        for jPos in range(iPos + 1, len(out_vars)): _add_to_Q(Q, iVar, out_vars[jPos], 2 * weight)
    # Termeni -2 * sum(in) * sum(out)
    for iVar in in_vars:
        for jVar in out_vars: _add_to_Q(Q, iVar, jVar, -2 * weight)

def _add_load_flow_constraint(Q: defaultdict, indices: VariableIndices, k: Any, u: str, v: str, weight: float):
    """ Impune actualizarea incarcarii cu penalizarea w*(Lw_v - Lw_u - diff*x_uv)^2."""
    data = indices.data; orders = data.orders
    x_idx = indices.x_idx; lw_idx = indices.lw_idx
    B_L = indices.B_L

    q_p = sum(float(o['weight']) for o in orders.values() if o['pickup'] == u)
    q_d = sum(float(o['weight']) for o in orders.values() if o['delivery'] == u)
    diff = q_p + q_d

    if (k, u, v) not in x_idx: return
    idx_X = x_idx[(k, u, v)]
    vars_Lv = [(lw_idx[(k, v, b)], 2.0 ** b) for b in range(B_L) if (k, v, b) in lw_idx]
    vars_Lu = [(lw_idx[(k, u, b)], 2.0 ** b) for b in range(B_L) if (k, u, b) in lw_idx]
    if not vars_Lv or not vars_Lu: return

    # Scrierea polinomului (A - B - C)^2 = A^2 + B^2 + C^2 - 2AB - 2AC + 2BC desfasurat
    # A=sum(Lv), B=sum(Lu), C=diff*x
    for iPos, (iVarA, cA) in enumerate(vars_Lv): # A^2
        _add_to_Q(Q, iVarA, iVarA, weight * (cA ** 2))
        for jPos in range(iPos + 1, len(vars_Lv)): _add_to_Q(Q, iVarA, vars_Lv[jPos][0], weight * (2 * cA * vars_Lv[jPos][1]))
    for iPos, (iVarB, cB) in enumerate(vars_Lu): # B^2
        _add_to_Q(Q, iVarB, iVarB, weight * (cB ** 2))
        for jPos in range(iPos + 1, len(vars_Lu)): _add_to_Q(Q, iVarB, vars_Lu[jPos][0], weight * (2 * cB * vars_Lu[jPos][1]))
    _add_to_Q(Q, idx_X, idx_X, weight * (diff ** 2)) # C^2
    for iVarA, cA in vars_Lv: # -2AB si -2AC
        for iVarB, cB in vars_Lu: _add_to_Q(Q, iVarA, iVarB, weight * (-2 * cA * cB))
        _add_to_Q(Q, iVarA, idx_X, weight * (-2 * cA * diff))
    for iVarB, cB in vars_Lu: # +2BC
        _add_to_Q(Q, iVarB, idx_X, weight * (2 * cB * diff))

def solve_qubo(qubo_dict, solver_params):
    print("  -> Rezolvare QUBO...")
    if not qubo_dict: return {}, 0.0  # Daca QUBO e gol
    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo_dict)
    sampler = hybrid.Loop(hybrid.SimulatedAnnealingProblemSampler(), max_iter=solver_params['max_iter'])
    result = sampler.run(hybrid.State.from_problem(bqm)).result()
    best_sample = result.samples.first
    return best_sample.sample, best_sample.energy

def reconstruct_routes(solution, indices, data):
    routes = defaultdict(list)
    inverse_x_map = {idx: key for key, idx in indices.x_idx.items()}
    active_arcs = {key for idx, key in inverse_x_map.items() if solution.get(idx, 0) == 1}
    if not active_arcs: return {}

    for vehicle_id, vehicle_data in data.vehicles.items():
        start_node = vehicle_data['init_loc']
        current_node = start_node
        route_k = [start_node]
        max_steps = len(data.locations) + 1
        for _ in range(max_steps):
            next_arc = next(((u, v) for k, u, v in active_arcs if k == vehicle_id and u == current_node), None)
            if not next_arc: break
            current_node = next_arc[1]
            if current_node in route_k: route_k.append(f"{current_node}_CICLU!"); break
            route_k.append(current_node)
            if current_node in data.depot_locations: break
        if len(route_k) > 1: routes[vehicle_id] = route_k
    return dict(routes)

def analyze_solution_violations(solution_dict, problem_data, variable_indices):
    print("  -> Analiza incalcarilor solutiei")
    violation_report = {'w1_visit': False, 'w2_flow': False, 'w3_capacity': False, 'w5_deadline': False,
                        'w6_depot': False}

    for idx, val in solution_dict.items():
        if val == 1:
            if idx in variable_indices.slack_cap_idx.values(): violation_report['w3_capacity'] = True
            if idx in variable_indices.slack_deadline_idx.values(): violation_report['w5_deadline'] = True

    reconstructed_routes = reconstruct_routes(solution_dict, variable_indices, problem_data)

    if not reconstructed_routes:
        violation_report['w1_visit'], violation_report['w2_flow'], violation_report['w6_depot'] = True, True, True
    else:
        visited_locations = {loc for route in reconstructed_routes.values() for loc in route}
        if problem_data.client_locations - visited_locations:
            violation_report['w1_visit'] = True
        for vehicle_id, route in reconstructed_routes.items():
            depot = problem_data.vehicles[vehicle_id]['init_loc']
            if route[0] != depot: violation_report['w6_depot'] = True
            if len(route) > 2 and route[-1] != depot: violation_report['w6_depot'] = True
            if len(route) < 3 and len(problem_data.client_locations) > 0: violation_report['w2_flow'] = True  # Ruta prea scurta

    return violation_report

def plot_solution_routes(routes, problem_data, title):
    if not routes:
        print("  -> Vizualizare omisa (nu exista rute)")
        return
    print("  -> Generare vizualizare")
    plt.figure(figsize=(10, 7))
    colors = plt.cm.get_cmap('tab10', len(routes))

    for loc_id in problem_data.locations:
        coords = problem_data.get_coords(loc_id)
        if coords:
            marker, size, color = ('s', 100, 'red') if loc_id in problem_data.depot_locations else ('o', 60, 'blue')
            plt.scatter(coords[0], coords[1], c=color, marker=marker, s=size, zorder=5)
            plt.text(coords[0], coords[1] + 0.1, loc_id, fontsize=9)

    for i, (vehicle_id, route) in enumerate(routes.items()):
        route_coords = [problem_data.get_coords(loc) for loc in route if problem_data.get_coords(loc)]
        if len(route_coords) > 1:
            plt.plot([c[0] for c in route_coords], [c[1] for c in route_coords],
                     marker='>', linestyle='-', color=colors(i), label=f'Vehicul {vehicle_id}')
    plt.title(title)
    plt.xlabel("Coordonata X")
    plt.ylabel("Coordonata Y")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

def save_results(weights, solution, energy, output_dir, case_name):
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"{case_name}_final_solution.txt")
    with open(fname, 'w') as f:
        f.write(f"# Solutie valida gasita pentru: {case_name}\n")
        f.write(f"# Energie: {energy:.4f}\n")
        f.write("# Ponderi finale folosite:\n")
        f.write(json.dumps(weights, indent=2) + "\n")
        f.write("# Solutie:\n")
        for k, v in sorted(solution.items()):
            f.write(f"{k} {v}\n")
    print(f"  -> Rezultate finale salvate in: {fname}")

def auto_tune_and_solve(config):
    """
    Orchestreaza intregul proces: ajustare ponderi, rezolvare, analiza.
    """
    print("Incepe procesul de reglare a ponderilor si rezolvare VRP-QUBO")

    try:
        with open(config["DATASET_FILE_PATH"], 'r', encoding='utf-8') as f:
            full_dataset = json.load(f)
    except FileNotFoundError:
        print(f"Eroare: Fisierul dataset '{config['DATASET_FILE_PATH']}' nu a fost gasit.")
        return

    weights = config["INITIAL_QUBO_WEIGHTS"].copy()
    tuning_params = config["TUNING_PARAMS"]

    for i in range(tuning_params["MAX_ITERATIONS"]):
        print(f"\n" + "=" * 20 + f" Iteratia de ajustare #{i + 1}/{tuning_params['MAX_ITERATIONS']} " + "=" * 20)
        print(f"Ponderi curente: { {k: f'{v:.2f}' for k, v in weights.items()} }")

        problem_data = ProblemData(full_dataset, config["CASE_STUDY_NAME"], config["PROBLEM_PARAMS"])
        variable_indices = VariableIndices(problem_data, config["PROBLEM_PARAMS"]['rho'])

        qubo_dict = QUBOBuilder(problem_data, variable_indices, weights, config["PROBLEM_PARAMS"]).build()

        solution_dict, energy = solve_qubo(qubo_dict, config["SOLVER_PARAMS"])
        if not solution_dict:
            print("Eroare: Solver-ul nu a returnat o solutie. Se opreste.")
            break

        violation_report = analyze_solution_violations(solution_dict, problem_data, variable_indices)
        print(f"  -> Raport incalcari: {violation_report}")

        is_valid_solution = not any(violation_report.values())
        if is_valid_solution:
            print(f"Ponderile finale optime gasite la iteratia {i + 1}:")
            print(json.dumps(weights, indent=2))

            final_routes = reconstruct_routes(solution_dict, variable_indices, problem_data)
            save_results(weights, solution_dict, energy, config["OUTPUT_DIR"], config["CASE_STUDY_NAME"])
            plot_solution_routes(final_routes, problem_data, f"Solutie valida VRP - {config['CASE_STUDY_NAME']}")
            return

        print("  -> Actualizare ponderi")
        for w_key, is_violated in violation_report.items():
            if w_key == 'w0': continue
            if is_violated:
                weights[w_key] *= tuning_params["INCREASE_FACTOR"]
            else:
                weights[w_key] *= tuning_params["DECREASE_FACTOR"]
    else:
        print(f"Nu s-a gasit o solutie valida in {tuning_params['MAX_ITERATIONS']} iteratii.")

if __name__ == "__main__":
    auto_tune_and_solve(CONFIG)