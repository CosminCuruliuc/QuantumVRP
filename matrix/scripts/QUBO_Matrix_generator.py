import json
import math
import os
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple

HOURS_PER_DAY = 24.0
DEFAULT_AVG_SPEED_KMH = 50.0
DEFAULT_SERVICE_TIME_HOURS = 0.5 # 30 minute
B_SLACK_DEADLINE_FIXED = 3
FLOAT_EPSILON = sys.float_info.epsilon

class ProblemData:
    """
    Stocheaza si pre-proceseaza datele de intrare pentru un studiu de caz VRPPD,
    extrase dintr-un set de date dat.
    """
    def __init__(self, dataset: Dict[str, Any], case_study_data: Dict[str, Any], params: Dict[str, Any]):
        """
        Initializeaza datele problemei pentru un studiu de caz specific.

        Args:
            dataset: Dictionarul complet incarcat din JSON (pt distante).
            case_study_data: Dictionarul continand datele studiului de caz curent.
            params: Dictionar cu parametri aditionali (avg_speed_kmh, service_time).
        """
        self.case_study_name = case_study_data.get("name", "Studiu_Necunoscut")
        self.case_study = case_study_data
        self.params = params
        self.avg_speed_kmh = params.get('avg_speed_kmh', DEFAULT_AVG_SPEED_KMH)
        self.service_time = params.get('service_time', DEFAULT_SERVICE_TIME_HOURS)

        print(f"Initializare date pentru studiul de caz: {self.case_study_name}")

        self._extract_data()
        self._calculate_locations()
        self._calculate_distances_times(dataset.get('driving_distances_km', {}))
        self._validate_data()

    def _extract_data(self):
        """ Extrage comenzile si vehiculele specifice studiului de caz."""
        orders_list = self.case_study.get('client_orders', [])
        providers_list = self.case_study.get('transport_providers', [])

        self.orders = {o['no']: {'pickup': o['source'],
                                 'delivery': o['destination'],
                                 'deadline_hours': float(o.get('delivery_interval_days', 99)) * HOURS_PER_DAY,
                                 'weight': float(o.get('weight_t', 0)),
                                 'volume': float(o.get('volume_m3', 0)) }
                       for o in orders_list}

        self.vehicles = {p['no']: {'init_loc': p['initial_location'],
                                   'cap_weight': float(p.get('weight_capacity_t', 0)),
                                   'cap_volume': float(p.get('volume_capacity_m3', 0)),
                                   'cost_km': float(p.get('cost_EUR_km', 1.0))}
                         for p in providers_list}

        if not self.orders: print("Avertisment: Nicio comanda gasita in acest studiu de caz.", file=sys.stderr)
        if not self.vehicles: print("Avertisment: Niciun vehicul gasit in acest studiu de caz.", file=sys.stderr)

    def _calculate_locations(self):
        """ Determina setul de locatii unice din studiul de caz curent."""
        locs = set(self.case_study.get("locations", []))
        if not locs:
            locs = set(v['init_loc'] for v in self.vehicles.values())
            locs.update(o['pickup'] for o in self.orders.values())
            locs.update(o['delivery'] for o in self.orders.values())
        self.locations = sorted(list(locs))
        self.client_locations = set(o['pickup'] for o in self.orders.values()) | \
                                set(o['delivery'] for o in self.orders.values())
        self.depot_locations = set(v['init_loc'] for v in self.vehicles.values())
        print(f"  Locatii identificate: {len(self.locations)} (Clienti: {len(self.client_locations)}, Depozite: {len(self.depot_locations)})")

    def _calculate_distances_times(self, dist_table_full: Dict):
        """ Calculeaza distantele si timpii de parcurs intre locatiile studiului."""
        self.dist = {}
        self.time_uv = {}
        missing_distances = []
        for u in self.locations:
            for v in self.locations:
                if u == v:
                    self.dist[(u, v)], self.time_uv[(u, v)] = 0.0, 0.0
                else:
                    dd = dist_table_full.get(u, {}).get(v, dist_table_full.get(v, {}).get(u))
                    if dd is None:
                        dd = float('inf')
                        if (u, v) not in missing_distances and (v, u) not in missing_distances:
                             missing_distances.append((u, v))
                    self.dist[(u, v)] = float(dd)
                    self.time_uv[(u, v)] = float(dd) / self.avg_speed_kmh if dd != float('inf') else float('inf')

        if missing_distances:
            print(f"Avertisment: Distante lipsa pentru perechile: {missing_distances}. Se foloseste infinit.", file=sys.stderr)

    def _validate_data(self):
        """ Efectueaza validari de baza ale datelor studiului de caz."""
        error_found = False
        for o_id, order in self.orders.items():
            if order['pickup'] not in self.locations or order['delivery'] not in self.locations:
                print(f"Eroare: Locatie invalida pt comanda {o_id} ('{order['pickup']}'/'{order['delivery']}').", file=sys.stderr)
                error_found = True
        for v_id, vehicle in self.vehicles.items():
             if vehicle['init_loc'] not in self.locations:
                 print(f"Eroare: Locatie initiala invalida pt vehicul {v_id} ('{vehicle['init_loc']}').", file=sys.stderr)
                 error_found = True
        if error_found:
             raise ValueError("Date invalide detectate in studiul de caz.")

    def get_max_deadline_hours(self) -> float:
        """ Returneaza cel mai mare termen limita (in ore) din comenzi."""
        return max((o.get('deadline_hours', 0.0) for o in self.orders.values()), default=0.0)

    def get_max_vehicle_capacity(self) -> float:
        """ Returneaza capacitatea maxima (greutate) a unui vehicul."""
        return max((v.get('cap_weight', 0.0) for v in self.vehicles.values()), default=0.0)

class VariableIndices:
    """
    Gestioneaza crearea si maparea indicilor variabilelor QUBO.
    Calculeaza dinamic numarul de biti necesari.
    """
    def __init__(self, data: ProblemData, rho: float):
        """
        Initializeaza si calculeaza bitii / creeaza indicii.

        Args:
            data: Obiectul ProblemData cu datele studiului de caz.
            rho: Parametrul de scalare a capacitatii.
        """
        self.data = data
        self.rho = max(rho, FLOAT_EPSILON)
        self.idx_count = 0
        self.x_idx: Dict[Tuple[Any, str, str], int] = {}
        self.t_idx: Dict[Tuple[str, int], int] = {}
        self.lw_idx: Dict[Tuple[Any, str, int], int] = {}
        self.slack_deadline_idx: Dict[Tuple[Any, int], int] = {}
        self.slack_cap_idx: Dict[Tuple[Any, str, int], int] = {}

        self._calculate_bits()
        self._create_indices()
        print(f"  Variabile QUBO create: {self.idx_count} (rho={self.rho:.2f})")
        print(f"    Biti calculati -> Timp: {self.B_T}, Incarcatura: {self.B_L}, Slack Deadline: {self.B_SLACK_DEADLINE}")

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
            scaled_cap = math.floor(vehicle['cap_weight'] / self.rho)
            bits_needed = max(1, math.ceil(math.log2(scaled_cap + 1))) if scaled_cap > 0 else 1
            self.bits_needed_cap_slack[k] = bits_needed

    def _create_indices(self):
        """ Genereaza indici numerici unici pentru variabilele QUBO."""
        # 1. Rutare: x(k, u, v)
        for k in self.data.vehicles:
            for u in self.data.locations:
                for v in self.data.locations:
                    if u != v and self.data.dist.get((u, v), float('inf')) != float('inf'):
                        self.x_idx[(k, u, v)] = self.idx_count; self.idx_count += 1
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
    """ Impune actualizarea incarcarii: penalizeaza w*(Lw_v - Lw_u - diff*x_uv)^2."""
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

    # Extinderea (A - B - C)^2 = A^2 + B^2 + C^2 - 2AB - 2AC + 2BC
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

def export_Q_sparse(Q: defaultdict, nvars: int, fname: str, case_info: str = ""):
    """ Exporta matricea QUBO in format spars (i j valoare)."""
    keys_sorted = sorted(Q.keys())
    try:
        os.makedirs(os.path.dirname(fname) or '.', exist_ok=True)
        with open(fname, "w") as f:
            f.write(f"# VRPPD QUBO matrix (sparse format), dimension={nvars}\n")
            if case_info: f.write(f"# Generated for case study: {case_info}\n")
            for (i, j) in keys_sorted:
                val = Q.get((i, j), 0.0)
                if abs(val) > FLOAT_EPSILON:
                    f.write(f"{i} {j} {val:.8f}\n")
        print(f"  Matricea QUBO exportata (spars): {fname}")
    except IOError as e:
        print(f"Eroare la scrierea fisierului spars '{fname}': {e}", file=sys.stderr)

if __name__ == "__main__":
    JSON_FILE_PATH = '../../datasets/dataset.json'
    OUTPUT_DIR = '../samples/generated_qubo_final'

    QUBO_WEIGHTS = {
        'w0': 1.0,    # Cost
        'w1': 10000.0, # Vizitare Unica
        'w2': 10000.0, # Flux
        'w3': 1500.0, # Capacitate
        'w4': 1200.0, # Precedenta
        'w5': 1000.0  # Timp (Deadline)
    }
    QUBO_PARAMS = {
        'rho': 1.0,
        'service_time': DEFAULT_SERVICE_TIME_HOURS,
        'avg_speed_kmh': DEFAULT_AVG_SPEED_KMH
    }

    print("-" * 60)
    print("Generator de matrici QUBO")
    print(f"- Dataset: {JSON_FILE_PATH}")
    print(f"- Director Output: {OUTPUT_DIR}")
    print("-" * 60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        print(f"Incarcare dataset din {JSON_FILE_PATH}")
        with open(JSON_FILE_PATH, 'r', encoding='utf-8') as f:
            full_dataset = json.load(f)
        print("Dataset incarcat.")
        case_studies = full_dataset.get("case_studies", [])
        if not case_studies:
             print("EROARE: Nu s-au gasit studii de caz ('case_studies') in dataset.", file=sys.stderr)
             sys.exit(1)

        successful_runs = 0
        for case_data in case_studies:
            case_name = case_data.get("name")
            if not case_name:
                print("Avertisment: Studiu de caz fara nume ('name') gasit. Se ignora.", file=sys.stderr)
                continue

            print(f"\n Procesare Studiu de Caz: {case_name}")
            try:
                problem_data = ProblemData(full_dataset, case_data, QUBO_PARAMS)
                variable_indices = VariableIndices(problem_data, QUBO_PARAMS['rho'])
                nvars = variable_indices.idx_count

                builder = QUBOBuilder(problem_data, variable_indices, QUBO_WEIGHTS, QUBO_PARAMS)
                Q_matrix = builder.build()

                case_name_safe = case_name.replace(' ', '_').replace('-', '_')
                sparse_fname = os.path.join(OUTPUT_DIR, f"QUBO_{case_name_safe}_final_sparse.txt")
                export_Q_sparse(Q_matrix, nvars, sparse_fname, case_name)
                successful_runs += 1

            except (ValueError, KeyError) as e_case:
                 print(f"Eroare la procesarea studiului '{case_name}': {e_case}", file=sys.stderr)
            except Exception as e_case_general:
                 print(f"Eroare neasteptata la procesarea studiului '{case_name}':", file=sys.stderr)
                 import traceback
                 traceback.print_exc()

        print("-" * 60)
        print(f"Procesare finalizata. S-au generat matrici QUBO pentru {successful_runs}/{len(case_studies)} studii de caz.")
        print(f"Fisierele au fost salvate in directorul: {os.path.abspath(OUTPUT_DIR)}")
        print("-" * 60)

    except FileNotFoundError:
        print(f"Eroare: Fisierul dataset '{JSON_FILE_PATH}' nu a fost gasit.", file=sys.stderr)
    except json.JSONDecodeError:
         print(f"Eroare: Fisierul dataset '{JSON_FILE_PATH}' nu contine JSON valid.", file=sys.stderr)
    except Exception as e:
        print(f"Eroare neasteptata inainte de procesarea studiilor:", file=sys.stderr)
        import traceback
        traceback.print_exc()