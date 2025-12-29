import json
import math
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt

HOURS_PER_DAY = 24.0
DEFAULT_AVG_SPEED_KMH = 50.0
DEFAULT_SERVICE_TIME_HOURS = 0.5 # 30 minute
B_SLACK_DEADLINE_FIXED = 3
FLOAT_EPSILON = sys.float_info.epsilon

class ProblemData:
    """
    Stocheaza si pre-proceseaza datele de intrare pentru un studiu de caz VRPPD.
    Incarca comenzile, vehiculele, locatiile, coordonatele
    si calculeaza distantele/timpii.
    """
    def __init__(self, dataset: Dict[str, Any], case_study_name: str, params: Dict[str, Any]):
        """
        Initializeaza datele problemei.

        Args:
            dataset: Dictionarul complet incarcat din JSON.
            case_study_name: Numele studiului de caz de procesat.
            params: Dictionar cu parametri aditionali (avg_speed_kmh, service_time).
        """
        self.case_study_name = case_study_name
        self.params = params
        self.avg_speed_kmh = params.get('avg_speed_kmh', DEFAULT_AVG_SPEED_KMH)
        self.service_time = params.get('service_time', DEFAULT_SERVICE_TIME_HOURS)

        self.case_study = next((study for study in dataset.get("case_studies", [])
                                if study.get("name") == case_study_name), None)
        if self.case_study is None:
            raise ValueError(f"Studiul de caz '{case_study_name}' nu a fost gasit.")

        print(f"Initializare date pentru studiul de caz: {self.case_study_name}")

        self.locations_coords = dataset.get("locations_coordinates", {})
        if not self.locations_coords:
            print("Avertisment: Coordonatele locatiilor ('locations_coordinates') lipsesc din dataset. Vizualizarea nu va fi posibila.", file=sys.stderr)

        self._extract_data(dataset)
        self._calculate_locations()
        self._calculate_distances_times(dataset.get('driving_distances_km', {}))
        self._validate_data()

    def _extract_data(self, dataset):
        """ Extrage comenzile si vehiculele din datele studiului de caz."""
        orders_list = self.case_study.get('client_orders', [])
        providers_list = self.case_study.get('transport_providers', [])
        self.orders = {o['no']: {'pickup': o['source'], 'delivery': o['destination'],
                                 'deadline_hours': float(o.get('delivery_interval_days', 99)) * HOURS_PER_DAY,
                                 'weight': float(o.get('weight_t', 0)),
                                 'volume': float(o.get('volume_m3', 0)) }
                       for o in orders_list}
        self.vehicles = {p['no']: {'init_loc': p['initial_location'],
                                   'cap_weight': float(p.get('weight_capacity_t', 0)),
                                   'cap_volume': float(p.get('volume_capacity_m3', 0)),
                                   'cost_km': float(p.get('cost_EUR_km', 1.0))}
                         for p in providers_list}
        if not self.orders: print("Avertisment: Nicio comanda definita.", file=sys.stderr)
        if not self.vehicles: print("Avertisment: Niciun vehicul definit.", file=sys.stderr)

    def _calculate_locations(self):
        """ Determina setul de locatii unice."""
        locs = set(self.case_study.get("locations", []))
        if not locs:
            locs = set(v['init_loc'] for v in self.vehicles.values())
            locs.update(o['pickup'] for o in self.orders.values())
            locs.update(o['delivery'] for o in self.orders.values())
        self.locations = sorted(list(locs))
        self.client_locations = set(o['pickup'] for o in self.orders.values()) | \
                                set(o['delivery'] for o in self.orders.values())
        self.depot_locations = set(v['init_loc'] for v in self.vehicles.values())
        print(f"  Locatii definite: {len(self.locations)} (Clienti: {len(self.client_locations)}, Depozite: {len(self.depot_locations)})")

    def _calculate_distances_times(self, dist_table_full: Dict):
        """ Calculeaza distantele si timpii de parcurs."""
        self.dist = {}
        self.time_uv = {}
        missing_distances = []
        for u in self.locations:
            for v in self.locations:
                if u == v: self.dist[(u, v)], self.time_uv[(u, v)] = 0.0, 0.0
                else:
                    dd = dist_table_full.get(u, {}).get(v, dist_table_full.get(v, {}).get(u))
                    if dd is None:
                        dd = float('inf')
                        if (u, v) not in missing_distances and (v, u) not in missing_distances:
                             missing_distances.append((u, v))
                    self.dist[(u, v)] = float(dd)
                    self.time_uv[(u, v)] = float(dd) / self.avg_speed_kmh if dd != float('inf') else float('inf')
        if missing_distances:
            print(f"Avertisment: Distante lipsa pt: {missing_distances}. Se foloseste infinit.", file=sys.stderr)

    def _validate_data(self):
        """ Efectueaza validari de baza ale datelor."""
        error_found = False
        for o_id, order in self.orders.items():
            if order['pickup'] not in self.locations or order['delivery'] not in self.locations:
                print(f"Eroare: Locatie invalida pt comanda {o_id}.", file=sys.stderr); error_found=True
        for v_id, vehicle in self.vehicles.items():
             if vehicle['init_loc'] not in self.locations:
                 print(f"Eroare: Locatie initiala invalida pt vehicul {v_id}.", file=sys.stderr); error_found=True
        if self.locations_coords:
             for loc in self.locations:
                  if loc not in self.locations_coords:
                       print(f"Avertisment: Coordonate lipsa pentru locatia '{loc}'. Vizualizarea poate fi incompleta.", file=sys.stderr)

        if error_found: raise ValueError("Date invalide detectate.")
        print("  Validare preliminara date OK.")

    def get_max_deadline_hours(self) -> float:
        """ Returneaza termenul limita maxim (in ore)."""
        return max((o.get('deadline_hours', 0.0) for o in self.orders.values()), default=0.0)

    def get_max_vehicle_capacity(self) -> float:
        """ Returneaza capacitatea maxima a vehiculelor."""
        return max((v.get('cap_weight', 0.0) for v in self.vehicles.values()), default=0.0)

    def get_coords(self, loc_id: str) -> Tuple[float, float] | None:
         """ Returneaza coordonatele (x, y) pentru o locatie data."""
         coords = self.locations_coords.get(loc_id)
         if coords and isinstance(coords, list) and len(coords) == 2:
             return tuple(coords)
         print(f"Avertisment: Coordonate invalide sau lipsa pentru '{loc_id}'.", file=sys.stderr)
         return None

class VariableIndices:
    """
    Genereaza si mapeaza indicii variabilelor QUBO, calculand dinamic
    numarul de biti necesari pentru timp, incarcatura si slack-ul de capacitate.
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
        print(f"  Mapare variabile QUBO finalizata ({self.idx_count} variabile).")
        print(f"    Biti -> T: {self.B_T}, L: {self.B_L}, SlackD: {self.B_SLACK_DEADLINE}")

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
            self.bits_needed_cap_slack[k] = max(1, math.ceil(math.log2(scaled_cap + 1))) if scaled_cap > 0 else 1

    def _create_indices(self):
        """ Genereaza indici numerici unici pentru variabile."""
        # x(k, u, v)
        for k in self.data.vehicles:
            for u in self.data.locations:
                for v in self.data.locations:
                    if u != v and self.data.dist.get((u, v), float('inf')) != float('inf'):
                        self.x_idx[(k, u, v)] = self.idx_count; self.idx_count += 1
        # T(loc, bit)
        for i in self.data.locations:
            for b in range(self.B_T): self.t_idx[(i, b)] = self.idx_count; self.idx_count += 1
        # Lw(k, loc, bit)
        for k in self.data.vehicles:
            for i in self.data.locations:
                for b in range(self.B_L): self.lw_idx[(k, i, b)] = self.idx_count; self.idx_count += 1
        # Slack_d(order, bit)
        for r in self.data.orders:
            for b in range(self.B_SLACK_DEADLINE): self.slack_deadline_idx[(r, b)] = self.idx_count; self.idx_count += 1
        # Slack_c(k, loc, bit)
        for k in self.data.vehicles:
            bits_needed = self.bits_needed_cap_slack[k]
            for i in self.data.locations:
                for b in range(bits_needed): self.slack_cap_idx[(k, i, b)] = self.idx_count; self.idx_count += 1

    def get_inverse_x_map(self) -> Dict[int, Tuple[Any, str, str]]:
        """ Returneaza maparea inversa index -> (k, u, v) pentru variabilele de rutare."""
        return {idx: key for key, idx in self.x_idx.items()}

def load_solution(solution_file: str) -> Dict[int, int]:
    """
    Citeste fisierul solutie in format 'index valoare'.

    Args:
        solution_file: Calea catre fisierul text cu solutia.

    Returns:
        Un dictionar {index_variabila: valoare (0 sau 1)}.

    Raises:
        FileNotFoundError: Daca fisierul nu este gasit.
        IOError: Pentru alte erori de citire.
        ValueError: Daca fisierul este gol sau invalid.
    """
    solution_dict = {}
    print(f"  Incarcare solutie din: {solution_file}")
    try:
        with open(solution_file, 'r') as f:
            line_num = 0
            for line in f:
                line_num += 1
                line = line.strip()
                if not line or line.startswith('#'): continue
                try:
                    parts = line.split()
                    if len(parts) >= 2:
                        var_idx = int(parts[0])
                        var_val = int(round(float(parts[1])))
                        if var_val not in [0, 1]:
                             print(f"Avertisment linia {line_num}: Valoare non-binara ({parts[1]}) pt index {var_idx}. Se ignora.", file=sys.stderr)
                             continue
                        solution_dict[var_idx] = var_val
                    else:
                         print(f"Avertisment linia {line_num}: Format invalid '{line}'. Ignor.", file=sys.stderr)
                except ValueError:
                    print(f"Avertisment linia {line_num}: Linie invalida '{line}'. Ignor.", file=sys.stderr)
    except FileNotFoundError:
        raise FileNotFoundError(f"Fisierul solutie '{solution_file}' nu a fost gasit.")
    except Exception as e:
        raise IOError(f"Eroare la citirea fisierului solutie '{solution_file}': {e}")

    if not solution_dict:
        raise ValueError(f"Fisierul solutie '{solution_file}' este gol sau invalid.")
    print(f"  Solutie incarcata: {len(solution_dict)} variabile definite.")
    return solution_dict

def reconstruct_routes(solution: Dict[int, int], indices: VariableIndices, data: ProblemData) -> Dict[Any, List[str]]:
    """
    Reconstruieste rutele vehiculelor din solutia QUBO.
    Construieste lanturi de arce si incearca sa le uneasca iterativ.
    """
    inverse_x_map = indices.get_inverse_x_map()
    active_arcs = [key for idx, key in inverse_x_map.items() if solution.get(idx, 0) == 1]

    if not active_arcs:
        print("Avertisment: Niciun arc activ (x=1) gasit in solutie.", file=sys.stderr)
        return {}
    print(f"  Arce active (x=1) identificate: {len(active_arcs)}")

    arcs_by_vehicle = defaultdict(list)
    for arc in active_arcs:
        arcs_by_vehicle[arc[0]].append(arc)

    final_routes = {}
    for vehicle_id, arcs in arcs_by_vehicle.items():
        if not arcs: continue

        chains = [[u, v] for _, u, v in arcs]

        while True:
            merged_in_pass = False
            i = 0
            while i < len(chains):
                j = i + 1
                while j < len(chains):
                    chain1 = chains[i]
                    chain2 = chains[j]

                    # Cazul 1: Sfarsitul lui chain1 se leaga de inceputul lui chain2
                    if chain1[-1] == chain2[0]:
                        chains[i].extend(chain2[1:])
                        chains.pop(j)
                        merged_in_pass = True
                        continue  # Continua cu verificarea pentru noul chain1

                    # Cazul 2: Sfarsitul lui chain2 se leaga de inceputul lui chain1
                    elif chain2[-1] == chain1[0]:
                        chains[j].extend(chain1[1:])
                        chains[i] = chains[j][:]  # Suprascrie chain1
                        chains.pop(j)
                        merged_in_pass = True
                        continue

                    j += 1
                i += 1

            if not merged_in_pass:
                break  # Daca nu s-a facut nicio unire intr-o trecere completa, oprim

        depot = data.vehicles[vehicle_id]['init_loc']
        main_route = None
        other_fragments = []

        for chain in chains:
            if depot in chain:
                if chain[0] != depot:
                    i = chain.index(depot)
                    chain = chain[i:] + chain[1:i + 1]
                main_route = chain
            else:
                other_fragments.append(chain)

        if main_route:
            final_routes[vehicle_id] = main_route

        if other_fragments:
            print(
                f"Avertisment (Vehicul {vehicle_id}): S-au gasit fragmente de rute neconectate de depozit: {other_fragments}",
                file=sys.stderr)

    print(f"  Rute reconstruite pentru {len(final_routes)} vehicule.")
    return final_routes

def plot_solution_routes(routes: Dict[Any, List[str]], problem_data: ProblemData,
                         title: str = "VRPPD Routes - QUBO Solution"):
    """
    Generate a graphical visualization of vehicle routes.

    Args:
        routes: Dictionary {vehicle_id: [location_list]} returned by `reconstruct_routes`.
        problem_data: The `ProblemData` object containing coordinates.
        title: Plot title.
    """
    if not problem_data.locations_coords:
        print("Route visualization is skipped (location coordinates are missing in the dataset).")
        return
    if not routes:
        print("Route visualization is skipped (no valid routes were reconstructed).")
        return

    print("Generating route visualization")
    plt.figure(figsize=(12, 8))
    num_vehicles = len(problem_data.vehicles)
    colors = plt.get_cmap('tab10', num_vehicles if num_vehicles > 0 else 1)

    all_x = []
    all_y = []
    plotted_coords = set()
    for loc_id in problem_data.locations:
        coords = problem_data.get_coords(loc_id)
        if coords:
            x, y = coords
            coord_tuple = tuple(coords)
            is_depot = loc_id in problem_data.depot_locations
            marker = 's' if is_depot else 'o'
            size = 100 if is_depot else 60
            color = 'red' if is_depot else 'blue'
            plt.scatter(
                x, y,
                c=color,
                marker=marker,
                s=size,
                zorder=5,
                label=f'Depot {loc_id}' if is_depot else None
            )
            if coord_tuple not in plotted_coords:
                plt.text(x + 0.1, y + 0.1, loc_id, fontsize=9)
                plotted_coords.add(coord_tuple)
            all_x.append(x)
            all_y.append(y)

    vehicle_ids = list(problem_data.vehicles.keys())
    plotted_vehicle_labels = set()
    for i, vehicle_id in enumerate(vehicle_ids):
        route = routes.get(vehicle_id)
        if not route:
            continue

        route_coords = []
        valid_route = True
        for loc_id in route:
            coords = problem_data.get_coords(loc_id)
            if coords:
                route_coords.append(coords)
            else:
                print(
                    f"Warning (Plot): Missing coordinates for {loc_id} "
                    f"in the route of vehicle {vehicle_id}. Route will not be fully plotted.",
                    file=sys.stderr
                )
                valid_route = False

        if not valid_route or len(route_coords) < 2:
            continue

        route_x = [c[0] for c in route_coords]
        route_y = [c[1] for c in route_coords]
        route_label = f'Vehicle {vehicle_id}'
        plt.plot(
            route_x,
            route_y,
            marker='>',
            linestyle='-',
            color=colors(i % colors.N),
            label=route_label if route_label not in plotted_vehicle_labels else "",
            markersize=5,
            linewidth=1.5,
            zorder=3
        )
        plotted_vehicle_labels.add(route_label)

    plt.title(title)
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    if all_x and all_y:
        margin_x = (max(all_x) - min(all_x)) * 0.1 + 1
        margin_y = (max(all_y) - min(all_y)) * 0.1 + 1
        plt.xlim(min(all_x) - margin_x, max(all_x) + margin_x)
        plt.ylim(min(all_y) - margin_y, max(all_y) + margin_y)

    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal')
    plt.tight_layout()

    plot_filename = title.replace(" ", "_") + ".png"
    plt.savefig(plot_filename)
    print(f"Route plot has been saved as: {plot_filename}")
    plt.show()

def decode_solution_meaning(dataset_file, case_study_name, solution_file):
    """
    Decodifica fiecare variabila activa (cu valoarea 1) din fisierul solutie.
    """
    with open(dataset_file, 'r', encoding='utf-8') as f:
        full_dataset = json.load(f)

    params = {'rho': 1.0}
    problem_data = ProblemData(full_dataset, case_study_name, params)
    variable_indices = VariableIndices(problem_data, params['rho'])

    inverse_map = {}
    for key, idx in variable_indices.x_idx.items():
        inverse_map[idx] = f"Ruta (x): Vehicul {key[0]}, Arc {key[1]} -> {key[2]}"
    for key, idx in variable_indices.t_idx.items():
        inverse_map[idx] = f"Timp (t): Locatie {key[0]}, Bit {key[1]}"
    for key, idx in variable_indices.lw_idx.items():
        inverse_map[idx] = f"Load (lw): Vehicul {key[0]}, Locatie {key[1]}, Bit {key[2]}"
    for key, idx in variable_indices.slack_deadline_idx.items():
        inverse_map[idx] = f"Slack Deadline: Comanda {key[0]}, Bit {key[1]}"
    for key, idx in variable_indices.slack_cap_idx.items():
        inverse_map[idx] = f"Slack Capacitate: Vehicul {key[0]}, Locatie {key[1]}, Bit {key[2]}"

    solution_dict = load_solution(solution_file)

    print("\n--- Variabile active (valoare=1) in solutie ---")
    active_vars_found = False
    sorted_keys = sorted(solution_dict.keys())

    for idx in sorted_keys:
        if solution_dict[idx] == 1:
            active_vars_found = True
            meaning = inverse_map.get(idx, "Index necunoscut (eroare de mapare)")
            print(f"Index {idx}: {meaning}")

    if not active_vars_found:
        print("Nicio variabila activa (cu valoarea 1) nu a fost gasita in solutie.")

def main():
    """ Functia principala pentru interpretarea solutiei QUBO VRPPD."""
    if len(sys.argv) < 4:
        print("Utilizare: python interpret_QUBO_solution.py <cale_dataset_json> <nume_studiu_caz> <cale_fisier_solutie>")
        print("Exemplu: python interpret_QUBO_solution.py ../../datasets/dataset.json \"Case Study 1\" ./results/solution.txt")
        sys.exit(1)

    dataset_file = sys.argv[1]
    case_study_name = sys.argv[2]
    solution_file = sys.argv[3]

    print("-" * 60)
    print("--- Interpretare Solutie QUBO pentru VRPPD ---")
    print(f"- Dataset: {dataset_file}")
    print(f"- Studiu de Caz: {case_study_name}")
    print(f"- Fisier Solutie: {solution_file}")
    print("-" * 60)

    try:
        print("Pas 1: Incarcare dataset complet")
        with open(dataset_file, 'r', encoding='utf-8') as f:
            full_dataset = json.load(f)
        print("Dataset incarcat.")

        print("Pas 2: Initializare date problema si mapare variabile")
        params = {'rho': 1.0, 'avg_speed_kmh': 50.0, 'service_time': 0.5}
        problem_data = ProblemData(full_dataset, case_study_name, params)
        variable_indices = VariableIndices(problem_data, params['rho'])

        print(f"Pas 3: Incarcare solutie din {solution_file}")
        solution_dict = load_solution(solution_file)

        print("Pas 4: Reconstructie rute")
        reconstructed_routes = reconstruct_routes(solution_dict, variable_indices, problem_data)

        print("=" * 60)
        print("Rezultate")
        print("=" * 60)
        if not reconstructed_routes:
            print("Nu s-au putut reconstrui rute valide din solutia furnizata.")
        else:
            total_cost_estimat = 0.0
            total_dist_estimata = 0.0
            print("Rute Reconstruite:")
            for vehicle_id, route in reconstructed_routes.items():
                route_str = " -> ".join(route)
                print(f"  Vehicul {vehicle_id}: {route_str}")
                route_cost, route_dist = 0.0, 0.0
                cost_km = problem_data.vehicles.get(vehicle_id, {}).get('cost_km', 1.0)
                valid_route_cost = True
                for i in range(len(route) - 1):
                    u, v = route[i], route[i+1]
                    dist_uv = problem_data.dist.get((u, v), float('inf'))
                    if dist_uv == float('inf'):
                        print(f"    Avertisment: Segment invalid {u}->{v} (distanta infinita).", file=sys.stderr)
                        valid_route_cost = False; break
                    route_dist += dist_uv
                    route_cost += dist_uv * cost_km
                if valid_route_cost:
                    print(f"    -> Distanta estimata: {route_dist:.2f} km | Cost estimat: {route_cost:.2f} EUR")
                    total_dist_estimata += route_dist; total_cost_estimat += route_cost
                else:
                    print(f"    -> Cost/Distanta invalida.")

            print("-" * 40)
            print(f"Distanta totala estimata: {total_dist_estimata:.2f} km")
            print(f"Cost total estimat: {total_cost_estimat:.2f} EUR")
            print("-" * 40)

        print("\nPas 6: Generare vizualizare rute")
        plot_title = f"VRPPD Routes - QUBO Solution ({case_study_name})"
        plot_solution_routes(reconstructed_routes, problem_data, title=plot_title)

    except FileNotFoundError as fnf:
        print(f"\nEroare: Fisierul necesar nu a fost gasit: {fnf}", file=sys.stderr)
    except (ValueError, KeyError, IOError) as e:
        print(f"\nEroare in timpul procesarii: {e}", file=sys.stderr)
    except Exception as e:
        print(f"\nEroare neasteptata:", file=sys.stderr)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()