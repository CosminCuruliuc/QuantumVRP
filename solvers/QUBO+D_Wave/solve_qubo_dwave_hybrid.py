import sys
import dimod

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
        print(f"Avertisment: Dimensiunea nu a fost gasita in header, dedus nvars={nvars}")
    elif nvars == 0 and not qubo:
        print("Eroare: Fisier QUBO gol sau format invalid (fara dimensiune si termeni).")
        sys.exit(1)

    return nvars, qubo

def solve_with_dwave_hybrid(qubo):
    """
    Rezolva QUBO folosind D-Wave Hybrid Solver Service (HSS).
    """
    print("Initializare model BQM din QUBO")
    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo)
    print(f"Model BQM creat cu {bqm.num_variables} variabile si {len(bqm.quadratic)} interactiuni patratice.")

    try:
        from dwave.system import LeapHybridSampler
        sampler = LeapHybridSampler()
    except Exception as e:
        print(f"Eroare la initializarea LeapHybridSampler: {e}")
        return None, None

    print("Se trimite problema catre solverul hibrid D-Wave")
    try:
        sampleset = sampler.sample(bqm, label=f"QUBO_Solve_{len(qubo)}")
        print("Rezolvare finalizata.")
        best_sample = sampleset.first.sample
        best_energy = sampleset.first.energy
        print(f"Cea mai buna energie gasita: {best_energy}")
        return best_sample, best_energy
    except Exception as e:
        print(f"Eroare in timpul rularii solverului hibrid: {e}")
        return None, None

def main():
    if len(sys.argv) < 2:
        print("Utilizare: python solve_qubo_dwave_hybrid.py <fisier_qubo_spars>")
        sys.exit(1)

    fname = sys.argv[1]
    print(f"Procesare fisier QUBO: {fname}")
    nvars, qubo_data = read_qubo_sparse(fname)

    if not qubo_data:
        print("Nu s-au putut citi datele QUBO.")
        sys.exit(1)

    print(f"QUBO citit: {nvars} variabile, {len(qubo_data)} termeni nenuli.")

    best_sample, best_energy = solve_with_dwave_hybrid(qubo_data)

    if best_sample is not None:
        print("-" * 30)
        print(f"Energia minima obtinuta: {best_energy:.5f}")

        count = 0
        non_zero_count = 0
        sorted_vars = sorted(best_sample.keys())
        for var in sorted_vars:
            val = best_sample[var]
            if val > 0.5:
                print(f" x[{var}] = {val}")
                non_zero_count += 1
            count += 1
            if non_zero_count >= 50 or count >= 100:
                 if count < len(sorted_vars): print("  ...")
                 break
        if non_zero_count == 0 and count > 0: print(" Toate variabilele afisate sunt 0")
        print("-" * 30)
    else:
        print("Rezolvarea QUBO a esuat.")

if __name__ == "__main__":
    main()