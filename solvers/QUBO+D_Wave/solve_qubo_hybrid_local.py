import sys
import os
import dimod
import hybrid

def read_qubo_sparse(filename):
    """
    Citeste fisier QUBO spars (i j valoare).
    Returneaza: (nvars, qubo_dict)
    """
    qubo = {}
    nvars = 0
    try:
        with open(filename, "r") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith("#"):
                    if "dimension=" in line:
                        try: nvars = int(line.split("dimension=")[1].strip())
                        except: pass
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        i, j, val = int(parts[0]), int(parts[1]), float(parts[2])
                        if i <= j: qubo[(i, j)] = val
                        else: qubo[(j, i)] = val
                    except ValueError:
                        print(f"Avertisment: Ignor linie nevalida: {line}")
    except FileNotFoundError:
        print(f"Eroare: Fisierul '{filename}' nu a fost gasit.")
        sys.exit(1)
    except Exception as e:
        print(f"Eroare la citirea fisierului '{filename}': {e}")
        sys.exit(1)

    if nvars == 0 and qubo:
        max_idx = 0
        for i, j in qubo.keys(): max_idx = max(max_idx, i, j)
        nvars = max_idx + 1
        print(f"Avertisment: Dimensiune nedetectata, dedus nvars={nvars}")
    elif nvars == 0 and not qubo:
        print("Eroare: Fisier QUBO gol sau invalid.")
        sys.exit(1)

    return nvars, qubo

def solve_qubo_hybrid_local(qubo, max_iter=10, num_reads_refine=10):
    """
    Rezolva QUBO folosind un workflow rulat local. Foloseste SimulatedAnnealing ca baza.
    """
    print("Initializare BQM din QUBO")
    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo)
    print(f"BQM creat: {bqm.num_variables} variabile, {len(bqm.quadratic)} interactiuni.")

    print(f"Construire workflow hibrid local (Loop cu SA, max_iter={max_iter})...")
    sa_sampler_hybrid = hybrid.SimulatedAnnealingProblemSampler(num_reads=1)
    workflow = hybrid.Loop(sa_sampler_hybrid, max_iter=max_iter)

    print("Pornire workflow hibrid local")
    initial_state = hybrid.State.from_problem(bqm)
    try:
        result_state = workflow.run(initial_state).result()
        intermediate_best_sample = result_state.samples.first
        print(f"Workflow finalizat. Energie intermediara: {intermediate_best_sample.energy:.5f}")
    except Exception as e:
         print(f"Eroare in timpul workflow-ului hibrid: {e}")
         return None, None

    print(f"Rafinare solutie cu SimulatedAnnealingSampler (num_reads={num_reads_refine})...")
    sa_sampler_refine = dimod.SimulatedAnnealingSampler()
    try:
        response = sa_sampler_refine.sample(bqm, initial_states=intermediate_best_sample.sample, num_reads=num_reads_refine)
        best_sample = response.first.sample
        best_energy = response.first.energy
        print("Rafinare finalizata.")
        return best_sample, best_energy
    except Exception as e:
        print(f"Eroare in timpul rafinarii cu SA: {e}")
        return intermediate_best_sample.sample, intermediate_best_sample.energy

def save_solution_to_file(solution_dict, energy, input_filename, output_filename):
    """
    Salveaza solutia QUBO (dictionar {var_index: value}) intr-un fisier text.

    Args:
        solution_dict: Dictionarul cu solutia {index: valoare (0 sau 1)}.
        energy: Energia corespunzatoare solutiei.
        input_filename: Numele fisierului QUBO original (pentru comentariu).
        output_filename: Numele fisierului in care se salveaza solutia.
    """
    print(f"Salvare solutie in fisier: {output_filename}")
    try:
        output_dir = os.path.dirname(output_filename)
        if output_dir:
             os.makedirs(output_dir, exist_ok=True)

        with open(output_filename, 'w') as f:
            f.write(f"# Solutie QUBO pentru: {os.path.basename(input_filename)}\n")
            f.write(f"# Energie minima gasita: {energy:.8f}\n")
            sorted_vars = sorted(solution_dict.keys())
            for var_index in sorted_vars:
                var_value = int(round(solution_dict[var_index]))
                f.write(f"{var_index} {var_value}\n")
        print(f"Solutie salvata cu succes in '{output_filename}'.")
    except IOError as e:
        print(f"Eroare la scrierea fisierului de solutie '{output_filename}': {e}", file=sys.stderr)
    except Exception as e:
         print(f"Eroare neasteptata la salvarea solutiei: {e}", file=sys.stderr)

def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Utilizare: python solve_qubo_hybrid_local.py <fisier_qubo_spars> [fisier_solutie_output]")
        print("\n  <fisier_qubo_spars>: Calea catre fisierul QUBO in format spars.")
        print("  [fisier_solutie_output]: (Optional) Calea catre fisierul unde va fi salvata solutia.")
        sys.exit(1)

    fname_qubo = sys.argv[1]
    if len(sys.argv) == 3:
        fname_solution_output = sys.argv[2]
    else:
        base_name, _ = os.path.splitext(os.path.basename(fname_qubo))
        output_dir = os.path.dirname(fname_qubo)
        fname_solution_output = os.path.join(output_dir, f"{base_name}_solution.txt")

    print(f"Procesare fisier QUBO: {fname_qubo}")
    nvars, qubo_data = read_qubo_sparse(fname_qubo)

    if not qubo_data: sys.exit(1)
    print(f"QUBO citit: {nvars} variabile, {len(qubo_data)} termeni nenuli.")

    best_sample_dict, best_energy = solve_qubo_hybrid_local(qubo_data, max_iter=20, num_reads_refine=20)

    if best_sample_dict is not None:
        print("-" * 30)
        print(f"Energia minima obtinuta (dupa rafinare): {best_energy:.5f}")
        save_solution_to_file(best_sample_dict, best_energy, fname_qubo, fname_solution_output)
        print("-" * 30)

    else:
        print("-" * 30)
        print("Rezolvarea QUBO locala a esuat. Nu s-a generat fisier de solutie.")
        print("-" * 30)

if __name__ == "__main__":
    main()