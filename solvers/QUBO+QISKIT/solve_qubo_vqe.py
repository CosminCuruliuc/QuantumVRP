import sys
import time
from qiskit_algorithms.minimum_eigensolvers import VQE
from qiskit.primitives import Estimator as LocalEstimator
from qiskit_algorithms.optimizers import SPSA
from qiskit.circuit.library import EfficientSU2
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qubo_utils import (
    read_qubo_sparse, build_quadratic_program, print_results,
    _get_qiskit_runtime_session, MAX_VARS_QUANTUM_SIM
)
try: from qiskit_ibm_runtime import Estimator as RuntimeEstimator, Session
except ImportError: RuntimeEstimator = None; Session = None

def solve_vqe(qp):
    """ Functia de rezolvare cu VQE. """
    solver_name = "VQE"
    print(f"-> Pornire solver: {solver_name}...")
    session, options = _get_qiskit_runtime_session()
    result = None
    backend_info = "(local simulator)"

    try:
        if session and RuntimeEstimator:
            print("    Utilizare IBM Runtime Estimator")
            options.resilience_level = 1 if "simulator" not in session.backend() else 0
            estimator_instance = RuntimeEstimator(session=session, options=options)
            backend_info = f"(Runtime: {session.backend()})"
        else:
            print("    Utilizare Local Estimator (simulator)...")
            estimator_instance = LocalEstimator()

        num_vars = qp.get_num_vars()
        ansatz = EfficientSU2(num_vars, reps=1, entanglement='linear')
        vqe_optimizer = SPSA(maxiter=80)

        vqe = VQE(estimator=estimator_instance, ansatz=ansatz, optimizer=vqe_optimizer)
        optimizer = MinimumEigenOptimizer(min_eigen_solver=vqe)

        print("    Pornire optimizare VQE")
        start_time = time.time()
        result = optimizer.solve(qp)
        end_time = time.time()
        solver_name += f" {backend_info}"
        print_results(solver_name, result, start_time, end_time)

    except Exception as e:
         print(f"    Eroare in timpul rularii VQE: {e}", file=sys.stderr)
         result = None
    finally:
        if session and hasattr(session, 'close'):
             try: session.close(); print("    -> Sesiune Runtime inchisa.");
             except Exception as e_close: print(f"    Avertisment: Eroare inchidere sesiune: {e_close}", file=sys.stderr)
    return result

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilizare: python solve_qubo_vqe.py <cale_fisier_qubo>")
        sys.exit(1)
    qubo_filename = sys.argv[1]

    print("Rezolvare QUBO cu VQE")
    try:
        nvars, qubo_map = read_qubo_sparse(qubo_filename)
        if nvars > MAX_VARS_QUANTUM_SIM:
             print(f"Avertisment: Numarul de variabile ({nvars}) este mare pentru simularea VQE (> {MAX_VARS_QUANTUM_SIM}). Poate fi foarte lent.", file=sys.stderr)
        qp = build_quadratic_program(nvars, qubo_map)
        solve_vqe(qp)
    except Exception as e:
        print(f"\nEroare: {e}", file=sys.stderr)
        sys.exit(1)