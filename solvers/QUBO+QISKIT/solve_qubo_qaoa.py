import sys
import time
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit.primitives import Sampler as LocalSampler
from qiskit_algorithms.optimizers import SLSQP
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qubo_utils import (
    read_qubo_sparse, build_quadratic_program, print_results,
    _get_qiskit_runtime_session, QISKIT_RUNTIME_AVAILABLE,
    MAX_VARS_QUANTUM_SIM
)

try:
    from qiskit_ibm_runtime import Sampler as RuntimeSampler, Session, Options as RuntimeOptions
except ImportError:
    RuntimeSampler = None
    Session = None
    RuntimeOptions = None

def solve_qaoa(qp):
    solver_name = "QAOA"
    print(f"-> Pornire solver: {solver_name}...")
    session, returned_options_config = _get_qiskit_runtime_session()

    sampler_instance = None
    result = None
    backend_info = "(local simulator)"

    try:
        if session and RuntimeSampler and RuntimeOptions:
            print("    Utilizare IBM Runtime Sampler...")
            actual_runtime_options = RuntimeOptions()

            if isinstance(returned_options_config, dict):
                if 'optimization_level' in returned_options_config:
                    actual_runtime_options.optimization_level = returned_options_config['optimization_level']

                if 'execution' in returned_options_config and isinstance(returned_options_config['execution'], dict):
                    execution_details = returned_options_config['execution']
                    if 'shots' in execution_details:
                        actual_runtime_options.execution.shots = execution_details['shots']

                if 'resilience_level' in returned_options_config and hasattr(actual_runtime_options,
                                                                             'resilience_level'):
                    actual_runtime_options.resilience_level = returned_options_config['resilience_level']

                if 'max_execution_time' in returned_options_config and hasattr(actual_runtime_options,
                                                                               'max_execution_time'):
                    actual_runtime_options.max_execution_time = returned_options_config['max_execution_time']

            elif returned_options_config is not None:
                print(
                    f"    Avertisment: Configuratia optiunilor primita nu este un dictionar ({type(returned_options_config)}). Se vor folosi optiuni implicite pentru RuntimeSampler.")

            try:
                sampler_instance = RuntimeSampler(session=session, options=actual_runtime_options)
                backend_info = f"(Runtime: {session.backend()})"
            except Exception as e_sampler_init:
                print(f"    Eroare la initializarea RuntimeSampler cu optiuni configurate: {e_sampler_init}",
                      file=sys.stderr)
                print("    Fallback la Local Sampler")
                if session and hasattr(session, 'close') and getattr(session, 'active', False):
                    try:
                        session.close()
                        print("    -> Sesiune Runtime inchisa.")
                    except Exception as e_close_fb:
                        print(f"    Avertisment: Eroare inchidere sesiune (fallback): {e_close_fb}", file=sys.stderr)
                session = None
                sampler_instance = LocalSampler()
                backend_info = "(local simulator - fallback)"

        else:
            if not QISKIT_RUNTIME_AVAILABLE:
                print("    IBM Runtime nu este disponibil sau configurat. Se utilizeaza Local Sampler.")
            elif not RuntimeSampler or not RuntimeOptions:
                print(
                    "    Componente 'qiskit-ibm-runtime' (Sampler, Options) nu au putut fi importate. Se utilizeaza Local Sampler.")
            elif not session:
                print("    Nu s-a putut crea sesiunea IBM Runtime. Se utilizeaza Local Sampler.")
            else:
                print("    Motiv necunoscut pentru fallback. Se utilizeaza Local Sampler.")

            print("    Utilizare Local Sampler")
            sampler_instance = LocalSampler()
            if session:
                if hasattr(session, 'close') and getattr(session, 'active', False):
                    try:
                        session.close()
                        print("    -> Sesiune Runtime inchisa.")
                    except Exception as e_close_fb:
                        print(f"    Avertisment: Eroare inchidere sesiune (fallback): {e_close_fb}", file=sys.stderr)
                session = None

        qaoa_optimizer = SLSQP(maxiter=50)
        qaoa = QAOA(sampler=sampler_instance, optimizer=qaoa_optimizer, reps=2)
        optimizer = MinimumEigenOptimizer(min_eigen_solver=qaoa)

        print("    Pornire optimizare QAOA")
        start_time = time.time()
        result = optimizer.solve(qp)
        end_time = time.time()

        solver_name_display = f"{solver_name} {backend_info}"
        print_results(solver_name_display, result, start_time, end_time)

    except Exception as e:
        print(f"    Eroare in timpul rularii QAOA: {e}", file=sys.stderr)
        result = None
    finally:
        if session and hasattr(session, 'close') and getattr(session, 'active', False):
            try:
                session.close()
                print("    -> Sesiune Runtime inchisa.")
            except Exception as e_close:
                print(f"    Avertisment: Eroare inchidere sesiune: {e_close}", file=sys.stderr)
    return result

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilizare: python solve_qubo_qaoa.py <cale_fisier_qubo>")
        sys.exit(1)
    qubo_filename = sys.argv[1]

    print("Rezolvare QUBO cu QAOA")
    try:
        nvars, qubo_map = read_qubo_sparse(qubo_filename)
        if nvars > MAX_VARS_QUANTUM_SIM:
            print(
                f"Avertisment: Numarul de variabile ({nvars}) este mare pentru simularea QAOA (> {MAX_VARS_QUANTUM_SIM}). Poate fi foarte lent.",
                file=sys.stderr)
        qp = build_quadratic_program(nvars, qubo_map)
        solve_qaoa(qp)
    except Exception as e:
        print(f"\nEroare: {e}", file=sys.stderr)
        sys.exit(1)