import sys
import os
import numpy as np
from dotenv import load_dotenv
from collections import defaultdict
from typing import Dict, Tuple, Optional

from qiskit_optimization import QuadraticProgram

QISKIT_RUNTIME_AVAILABLE = False
IBM_QUANTUM_API_TOKEN = None
try:
    from qiskit_ibm_runtime import (
        QiskitRuntimeService,
        Session,
        Options
    )
    QISKIT_RUNTIME_AVAILABLE = True
    load_dotenv()
    IBM_QUANTUM_API_TOKEN = os.getenv("QISKIT_IBM_TOKEN")
    print("Pachetul 'qiskit-ibm-runtime' si token-ul API au fost incarcate.")
except Exception as e:
    print(f"EROARE la initializarea Qiskit Runtime sau citirea token: {e}", file=sys.stderr)
    QiskitRuntimeService = None
    Session = None
    Options = None

FLOAT_EPSILON = sys.float_info.epsilon
MAX_VARS_EXACT = 22
MAX_VARS_QUANTUM_SIM = 30

def read_qubo_sparse(filename: str) -> Tuple[int, Dict[Tuple[int, int], float]]:
    """
    Citeste o matrice QUBO dintr-un fisier in format spars ('i j value').
    Liniile cu '#' sunt ignorate. Poate parsa '# dimension=N'.

    Args:
        filename: Calea catre fisierul QUBO.

    Returns:
        Tuplu (nvars, qubo_dict).

    Raises:
        FileNotFoundError, ValueError, IOError.
    """
    qubo = {}
    nvars = 0
    print(f"  Citire fisier QUBO: {filename}")
    try:
        with open(filename, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    if "dimension=" in line:
                        try: nvars = int(line.split("dimension=")[1].strip())
                        except ValueError: pass
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        i, j, val = int(parts[0]), int(parts[1]), float(parts[2])
                        if i <= j: qubo[(i, j)] = val
                        else: qubo[(j, i)] = val
                    except ValueError: pass
    except FileNotFoundError: raise FileNotFoundError(f"Fisierul QUBO '{filename}' negasit.")
    except Exception as e: raise IOError(f"Eroare citire '{filename}': {e}")

    if nvars == 0 and qubo:
        max_idx = max(max(i, j) for i, j in qubo.keys()) if qubo else -1
        nvars = max_idx + 1
        print(f"    Avertisment: Dimensiune (nvars) dedusa ca {nvars}.")
    elif nvars == 0 and not qubo: raise ValueError("Fisier QUBO gol/invalid.")
    print(f"  QUBO incarcat: {nvars} variabile, {len(qubo)} termeni.")
    return nvars, qubo

def build_quadratic_program(nvars: int, qubo: Dict[Tuple[int, int], float]) -> QuadraticProgram:
    """ Construieste un obiect Qiskit QuadraticProgram din datele QUBO. """
    print(f"  Construire QuadraticProgram pentru {nvars} variabile")
    qp = QuadraticProgram(name="VRPPD_QUBO")
    qp.binary_var_list(nvars, name='x')

    linear_coeffs = defaultdict(float)
    quadratic_coeffs = defaultdict(float)

    for (i, j), coef in qubo.items():
        if i == j:
            linear_coeffs[i] += coef
        else:
            quadratic_coeffs[(i, j)] = coef

    linear_filtered = {k: v for k, v in linear_coeffs.items() if abs(v) > FLOAT_EPSILON}

    qp.minimize(linear=linear_filtered, quadratic=quadratic_coeffs)
    print("  QuadraticProgram construit.")
    return qp

def _get_qiskit_runtime_session(backend_name="simulator_stabilizer") -> Tuple[Optional[Session], Optional[Options]]:
    """ Helper pentru initializarea sesiunii Qiskit Runtime. """
    session = None
    options = Options(optimization_level=3, execution={"shots": 1024})

    if QISKIT_RUNTIME_AVAILABLE and IBM_QUANTUM_API_TOKEN and QiskitRuntimeService is not None:
        print(f"    Incercare conectare IBM Runtime (Backend: {backend_name})")
        try:
            service = QiskitRuntimeService(channel="ibm_quantum", token=IBM_QUANTUM_API_TOKEN)
            print(f"      Serviciu conectat pentru cont: {service.active_account()}.")
            available_backends = service.backend_names()
            if backend_name not in available_backends:
                print(f"      Avertisment: Backend '{backend_name}' indisponibil. Se incearca 'ibm_simulator'.", file=sys.stderr)
                backend_name = "ibm_simulator"
                if backend_name not in available_backends:
                     backend_name = "simulator_stabilizer"
                     if backend_name not in available_backends:
                           print(f"Eroare: Nici '{backend_name}' nu este disponibil. Se renunta la Runtime.", file=sys.stderr)
                           return None, None

            print(f"      Utilizare backend: {backend_name}")
            options.resilience_level = 1 if "simulator" not in backend_name else 0

            session = Session(service=service, backend=backend_name)
            print(f"    -> Sesiune Runtime activa (ID: {session.session_id})")
            return session, options
        except Exception as e:
            print(f"    Eroare conectare/configurare IBM Runtime: {e}", file=sys.stderr)
            if session:
                try:
                    session.close()
                except:
                    pass
            return None, None
    else:
        return None, None

def print_results(solver_name: str, result_obj, start_time: float, end_time: float):
    """ Afiseaza rezultatele intr-un format standardizat. """
    print("-" * 30)
    print(f"Rezultat Solver: {solver_name}")
    print(f"Timp Executie: {end_time - start_time:.3f} sec")
    if result_obj:
        print(f"Valoare Obiectiv Gasita: {getattr(result_obj, 'fval', 'N/A'):.5f}")
        print("Solutia (variabile nenule ≈ 1):")
        variables = getattr(result_obj, 'variables_dict', getattr(result_obj, 'x', None))
        if isinstance(variables, dict) and variables:
            non_zero_count = 0
            try: sorted_vars = sorted(variables.items(), key=lambda item: int(item[0].split('_')[1]))
            except: sorted_vars = sorted(variables.items())
            for var_name, val in sorted_vars:
                 if abs(val - 1.0) < 1e-5:
                     print(f"  {var_name} = 1")
                     non_zero_count += 1
            if non_zero_count == 0: print("  (Toate variabilele sunt zero)")
        elif isinstance(variables, (list, np.ndarray)):
             non_zero_count = 0
             for i, val in enumerate(variables):
                  if abs(val - 1.0) < 1e-5:
                       print(f"  x_{i} = 1")
                       non_zero_count += 1
             if non_zero_count == 0: print("  (Toate variabilele sunt zero)")
        else: print("  (Dictionarul/vectorul de variabile este gol sau format necunoscut)")

        if hasattr(result_obj, 'samples') and result_obj.samples:
             print("\nMonstre gasite:")
             try:
                 sorted_samples = sorted(result_obj.samples, key=lambda s: (getattr(s,'status',0) != 0, s.fval, -getattr(s, 'probability', 0)))
             except:
                 sorted_samples = sorted(result_obj.samples, key=lambda s: s.fval)

             for i, sample in enumerate(sorted_samples[:min(5, len(result_obj.samples))]):
                 x_str = "".join(map(str, map(int, sample.x)))
                 prob_str = f", prob={sample.probability:.4f}" if hasattr(sample, 'probability') and sample.probability is not None else ""
                 status_str = f", status={sample.status.name}" if hasattr(sample,'status') else ""
                 print(f"  #{i+1}: fval={sample.fval:.4f}{prob_str}{status_str} | x={x_str[:60]}...")
             if len(result_obj.samples) > 5: print("      ...")
    else:
        print("Rezolvarea a esuat sau nu a produs un rezultat.")
    print("-" * 30)