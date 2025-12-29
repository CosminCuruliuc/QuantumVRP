import sys
import time
from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qubo_utils import read_qubo_sparse, build_quadratic_program, print_results, MAX_VARS_EXACT

def solve_exact(qp):
    """ Functia de rezolvare exacta. """
    solver_name = "Exact (NumPy)"
    print(f"-> Pornire solver: {solver_name}")
    try:
        solver = NumPyMinimumEigensolver()
        optimizer = MinimumEigenOptimizer(min_eigen_solver=solver)
        start_time = time.time()
        result = optimizer.solve(qp)
        end_time = time.time()
        print_results(solver_name, result, start_time, end_time)
        return result
    except Exception as e:
        print(f"  Eroare Solver {solver_name}: {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilizare: python solve_qubo_exact.py <cale_fisier_qubo>")
        sys.exit(1)
    qubo_filename = sys.argv[1]

    try:
        nvars, qubo_map = read_qubo_sparse(qubo_filename)
        if nvars > MAX_VARS_EXACT:
            print(f"Avertisment: Numarul de variabile ({nvars}) este mare pentru solverul exact (> {MAX_VARS_EXACT}). Poate dura foarte mult sau esua.", file=sys.stderr)
        qp = build_quadratic_program(nvars, qubo_map)
        solve_exact(qp)
    except Exception as e:
        print(f"\nEroare: {e}", file=sys.stderr)
        sys.exit(1)