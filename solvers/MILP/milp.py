import sys
import json

from pyomo.core import ConstraintList
from pyomo.environ import (
    ConcreteModel, RangeSet, Var, Objective,
    Binary, NonNegativeReals, value, SolverFactory
)
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import List, Dict, Any, Tuple

FLOAT_EPSILON = sys.float_info.epsilon

def build_PDPTW_model(
        num_vehicles: int,
        nodes: List[int],
        client_nodes: List[int],
        depot_idx: int,
        cost: Dict[Tuple[int, int], float],
        demand: Dict[int, float],
        vehicle_cap: float
) -> ConcreteModel:
    """
    Build the Pyomo model for PDPTW.

    Implements a MILP formulation for the basic vehicle routing problem.
    The objective is to minimize total cost, subject to vehicle capacity
    constraints and the requirement that each customer is visited exactly once.
    """
    print("    Initializing Pyomo model for PDPTW")
    model = ConcreteModel(name="PDPTW_Simplified")

    model.K = RangeSet(1, num_vehicles)
    model.V = RangeSet(0, len(nodes) - 1)
    model.VC = client_nodes

    # y[k] = 1 if vehicle k is used, 0 otherwise
    model.y = Var(model.K, domain=Binary)
    # x[k,i,j] = 1 if vehicle k travels arc (i,j), 0 otherwise
    model.x = Var(model.K, model.V, model.V, domain=Binary)

    model.u = Var(model.V, domain=NonNegativeReals)

    def total_cost_rule(m):
        return sum(cost.get((i, j), 1e7) * m.x[k, i, j]
                   for k in m.K for i in m.V for j in m.V)

    model.obj = Objective(rule=total_cost_rule, sense=1)

    model.Constraints = ConstraintList()

    # C1: Each customer is visited exactly once.
    for i in model.VC:
        model.Constraints.add(sum(model.x[k, j, i] for k in model.K for j in model.V) == 1)

    # C2: Flow conservation for each customer.
    for k in model.K:
        for j in model.VC:
            model.Constraints.add(sum(model.x[k, i, j] for i in model.V) ==
                                  sum(model.x[k, j, l] for l in model.V))

    # C3: A vehicle leaves the depot if and only if it is used (y[k]=1).
    for k in model.K:
        model.Constraints.add(sum(model.x[k, depot_idx, j] for j in model.VC) == model.y[k])

    # C4: A vehicle returns to the depot if and only if it is used (y[k]=1).
    for k in model.K:
        model.Constraints.add(sum(model.x[k, i, depot_idx] for i in model.VC) == model.y[k])

    # C5: Capacity constraint (applies only to used vehicles).
    for k in model.K:
        model.Constraints.add(
            sum(demand[j] * sum(model.x[k, i, j] for i in model.V) for j in model.VC)
            <= vehicle_cap * model.y[k]
        )

    # C6: Subtour elimination (MTZ formulation).
    M = vehicle_cap + 1  # Big-M constant
    for i in model.VC:
        for j in model.VC:
            if i != j:
                model.Constraints.add(
                    model.u[i] - model.u[j] +
                    M * sum(model.x[k, i, j] for k in model.K) <= M - demand[j]
                )

    # C7: Bounds for load variables 'u'.
    for i in model.VC:
        model.Constraints.add(model.u[i] >= demand[i])
        model.Constraints.add(model.u[i] <= vehicle_cap)

    # C8: Forbid self-loops (a node cannot connect to itself).
    for k in model.K:
        for i in model.V:
            model.Constraints.add(model.x[k, i, i] == 0)

    print("    Pyomo PDPTW model built.")
    return model


def plot_solution_routes(routes: Dict[Any, List[str]],
                         problem_data: Dict,
                         title: str,
                         output_path: str | None = None):
    """
    Generate a graphical visualization of the routes computed by the solver.
    Optionally save the figure to an image file.
    """
    locations_coords = problem_data.get('locations_coordinates')
    vehicles_data = problem_data.get('vehicles')

    if not locations_coords:
        print("Route plot skipped: missing location coordinates.", file=sys.stderr)
        return
    if not routes:
        print("Route plot skipped: no valid routes found in the solution.", file=sys.stderr)
        return

    print("Generating route visualization...")
    fig, ax = plt.subplots(figsize=(14, 9))

    try:
        colors = plt.get_cmap('tab10', max(1, len(routes)))
    except Exception:
        colors = plt.cm.get_cmap('tab10', max(1, len(routes)))

    depot_loc_names = set(v['initial_location'] for v in vehicles_data)
    all_locs_in_plot = set(loc for route in routes.values() for loc in route) | depot_loc_names

    for loc_id in sorted(list(all_locs_in_plot)):
        coords = locations_coords.get(loc_id)
        if coords and len(coords) == 2:
            x, y = coords
            is_depot = loc_id in depot_loc_names
            marker = 's' if is_depot else 'o'
            size = 120 if is_depot else 60
            color = 'red' if is_depot else 'blue'

            ax.scatter(x, y, c=color, marker=marker, s=size, zorder=5, label=loc_id if is_depot else None)
            ax.text(x + 0.3, y + 0.3, loc_id, fontsize=9, zorder=6)

    color_idx = 0
    for v_id, route_loc_ids in routes.items():
        if len(route_loc_ids) < 2:
            continue

        route_coords = [locations_coords.get(loc) for loc in route_loc_ids]
        if any(c is None for c in route_coords):
            continue

        color = colors(color_idx % colors.N)
        for j in range(len(route_coords) - 1):
            u_coords, v_coords = route_coords[j], route_coords[j + 1]
            dx, dy = v_coords[0] - u_coords[0], v_coords[1] - u_coords[1]
            if abs(dx) > FLOAT_EPSILON or abs(dy) > FLOAT_EPSILON:
                ax.arrow(
                    u_coords[0], u_coords[1], dx, dy,
                    head_width=1.5, head_length=2.5,
                    fc=color, ec=color, length_includes_head=True,
                    zorder=3, alpha=0.8
                )

        ax.plot([], [], color=color, label=f'Vehicle {v_id}')
        color_idx += 1

    ax.set_title(title, fontsize=16)
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.legend(loc='best', fontsize='medium')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()

    # Save figure if a path is provided
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Route figure saved to: {output_path}")

    plt.show()


def main():
    """
    Main function: loads data, iterates over each possible depot to build
    and solve a PDPTW model, and returns the best solution found.
    """
    JSON_FILE_PATH = '../../datasets/dataset.json'
    DEFAULT_CASE_STUDY = "Medium Complexity"
    case_study_to_run = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CASE_STUDY
    SOLVER_NAME = 'glpk'
    TIME_LIMIT = 60

    print("-" * 60)
    print("Iterative PDPTW solving using MILP")
    print(f"- Case study: {case_study_to_run}")
    print(f"- Solver: {SOLVER_NAME} (Time limit: {TIME_LIMIT}s)")
    print("-" * 60)

    try:
        print("Step 1: Load and prepare input data")
        with open(JSON_FILE_PATH, 'r', encoding='utf-8') as f:
            full_dataset = json.load(f)

        case_study_data = next(
            (s for s in full_dataset["case_studies"] if s["name"] == case_study_to_run),
            None
        )
        if not case_study_data:
            raise ValueError(f"Case study '{case_study_to_run}' not found.")

        locations = sorted(list(set(case_study_data["locations"])))
        loc_to_idx = {name: i for i, name in enumerate(locations)}
        idx_to_loc = {v: k for k, v in loc_to_idx.items()}
        num_nodes = len(locations)

        all_providers = case_study_data["transport_providers"]
        unique_depot_names = sorted(list(set(p['initial_location'] for p in all_providers)))

        best_solution_cost = float('inf')
        best_solution_routes = {}
        best_solution_title = ""

        print(f"\nStep 2: Testing {len(unique_depot_names)} depots: {unique_depot_names}")
        for depot_name in unique_depot_names:
            print(f"\nTesting depot: {depot_name}")

            providers_for_depot = [p for p in all_providers if p['initial_location'] == depot_name]
            if not providers_for_depot:
                print(f"  No vehicles found at depot '{depot_name}'. Continuing...")
                continue

            depot_idx = loc_to_idx[depot_name]
            num_vehicles_at_depot = len(providers_for_depot)
            vehicle_capacity = float(providers_for_depot[0]['weight_capacity_t'])

            print(
                f"  Customers: {len(case_study_data['client_orders'])}, "
                f"Vehicles at this depot: {num_vehicles_at_depot} "
                f"(Capacity: {vehicle_capacity}t)"
            )

            client_nodes_idx = []
            demand_idx = {i: 0.0 for i in range(num_nodes)}
            client_demands = defaultdict(float)
            for order in case_study_data["client_orders"]:
                client_demands[order['destination']] += float(order['weight_t'])

            for loc, dem in client_demands.items():
                if loc in loc_to_idx and loc != depot_name:
                    idx = loc_to_idx[loc]
                    client_nodes_idx.append(idx)
                    demand_idx[idx] = dem
            client_nodes_idx.sort()

            cost_idx = {}
            dist_data = full_dataset["driving_distances_km"]
            for i in range(num_nodes):
                for j in range(num_nodes):
                    dist = dist_data.get(idx_to_loc[i], {}).get(idx_to_loc[j])
                    cost_idx[(i, j)] = float(dist) if dist is not None else 1e7

            model = build_PDPTW_model(
                num_vehicles=num_vehicles_at_depot,
                nodes=list(range(num_nodes)),
                client_nodes=client_nodes_idx,
                depot_idx=depot_idx,
                cost=cost_idx,
                demand=demand_idx,
                vehicle_cap=vehicle_capacity
            )

            solver = SolverFactory(SOLVER_NAME)
            if SOLVER_NAME == 'glpk':
                solver.options['tmlim'] = TIME_LIMIT
            results = solver.solve(model, tee=False)

            if results.solver.termination_condition in ['optimal', 'feasible']:
                current_cost = value(model.obj)
                print(f"  Feasible solution found! Cost: {current_cost:.2f} km")

                if current_cost < best_solution_cost:
                    print("  This is the best solution found so far.")
                    best_solution_cost = current_cost

                    reconstructed_routes = {}
                    solution_arcs = defaultdict(list)
                    for k in model.K:
                        if value(model.y[k]) > 0.5:
                            for i in model.V:
                                for j in model.V:
                                    if value(model.x[k, i, j]) > 0.5:
                                        solution_arcs[k].append((i, j))

                    for k, arcs in solution_arcs.items():
                        if not arcs:
                            continue
                        route_map = {start: end for start, end in arcs}
                        route_idx = [depot_idx]
                        current_node = route_map.get(depot_idx)
                        while current_node is not None and current_node != depot_idx:
                            route_idx.append(current_node)
                            current_node = route_map.get(current_node)
                        route_idx.append(depot_idx)
                        v_id = providers_for_depot[k - 1]['no']
                        reconstructed_routes[v_id] = [idx_to_loc[idx] for idx in route_idx]

                    best_solution_routes = reconstructed_routes
                    best_solution_title = (
                        f"PDPTW solution (Depot: {depot_name}) - {case_study_to_run}"
                    )
            else:
                print(
                    f"  No feasible solution found for this depot. "
                    f"Status: {results.solver.termination_condition}"
                )

        print("\n" + "=" * 60)
        print("Best solution found")
        if best_solution_cost != float('inf'):
            print(f"Case study: {case_study_to_run}")
            print(f"Best minimized total cost: {best_solution_cost:.2f} km")
            print("Corresponding routes:")
            for v_id, route in best_solution_routes.items():
                print(f"    Vehicle {v_id}: {' -> '.join(route)}")

            plot_solution_routes(
                routes=best_solution_routes,
                problem_data={
                    'locations_coordinates': full_dataset.get('locations_coordinates'),
                    'vehicles': all_providers
                },
                title=best_solution_title,
                output_path=f"routes_{case_study_to_run.replace(' ', '_')}.png"
            )
        else:
            print("No feasible solution was found for any of the tested depots.")

    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
