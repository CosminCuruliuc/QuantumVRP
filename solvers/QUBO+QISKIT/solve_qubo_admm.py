import sys
import time
from qiskit_optimization.algorithms import ADMMOptimizer, SlsqpOptimizer
from qiskit_optimization.algorithms.admm_optimizer import ADMMParameters
from qubo_utils import read_qubo_sparse, build_quadratic_program, print_results

def solve_admm(qp):
    """ Functia de rezolvare cu ADMM. """
    solver_name = "ADMM"
    print(f"-> Pornire solver: {solver_name}...")
    try:
        sub_optimizer = None

        admm_params = ADMMParameters(rho_initial=1000, factor_c=10000, beta=1000, maxiter=150, tol=1e-4)
        optimizer = ADMMOptimizer(
            qubo_optimizer=sub_optimizer,
            continuous_optimizer=SlsqpOptimizer(),
            params=admm_params
        )
        start_time = time.time()
        result = optimizer.solve(qp)
        end_time = time.time()
        print_results(solver_name, result, start_time, end_time)
        return result
    except ValueError as ve:
         if "too many qubits" in str(ve): print(f"  EROARE: ADMM - subproblema prea mare ({ve})", file=sys.stderr)
         else: raise ve
         return None
    except Exception as e:
        print(f"  EROARE {solver_name}: {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilizare: python solve_qubo_admm.py <cale_fisier_qubo>")
        sys.exit(1)
    qubo_filename = sys.argv[1]

    print("Rezolvare QUBO cu ADMM")
    try:
        nvars, qubo_map = read_qubo_sparse(qubo_filename)
        qp = build_quadratic_program(nvars, qubo_map)
        solve_admm(qp)
    except Exception as e:
        print(f"\nEroare: {e}", file=sys.stderr)
        sys.exit(1)