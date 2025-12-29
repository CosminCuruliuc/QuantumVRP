# QuantumVRP — Quantum Vehicle Routing Problem

A research project implementing **quantum** and **classical** optimization solvers for the **Vehicle Routing Problem with Pickup and Delivery (VRPPD)** using a **QUBO (Quadratic Unconstrained Binary Optimization)** formulation.

## Overview

This project explores multiple approaches to solve VRP variants:

- **Quantum algorithms (Qiskit):** VQE, QAOA, ADMM
- **Hybrid quantum–classical:** D-Wave hybrid solvers
- **Classical baselines:** Genetic Algorithms, MILP formulation
- **QUBO generation:** Efficient sparse matrix representation

Designed for research and benchmarking, enabling comparison between quantum and classical approaches for vehicle routing optimization.

## Project structure

```text
QuantumVRP/
├── solvers/                          # Optimization solvers
│   ├── QUBO+QISKIT/                  # Quantum solvers (IBM Qiskit)
│   │   ├── solve_qubo_vqe.py          # Variational Quantum Eigensolver
│   │   ├── solve_qubo_qaoa.py         # Quantum Approximate Optimization Algorithm
│   │   ├── solve_qubo_admm.py         # ADMM optimizer
│   │   ├── solve_qubo_exact.py        # Exact classical solver (NumPy)
│   │   └── qubo_utils.py              # Utility functions for QUBO processing
│   ├── QUBO+D_Wave/                  # D-Wave hybrid solvers
│   │   ├── solve_qubo_hybrid_local.py
│   │   └── solve_qubo_dwave_hybrid.py
│   ├── GA/                           # Genetic Algorithm
│   │   └── genetic_algorithm.py
│   └── MILP/                         # Mixed-Integer Linear Programming
│       └── milp.py
├── matrix/                           # QUBO matrix utilities
│   └── scripts/
│       ├── QUBO_Matrix_generator.py   # Generate QUBO matrices from VRP instances
│       ├── autotune_vrp_solver.py     # Parameter tuning for solvers
│       └── interpret_QUBO_solution.py # Parse and validate solutions
├── visualisations/                   # Visualization tools
│   ├── generate_graph.py              # Network visualization
│   └── generate_histogram.py          # Result analysis plots
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment configuration template
└── README.md                         # This file
```

## Quick start

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/QuantumVRP.git
   cd QuantumVRP
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   ```

   - macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure credentials (optional: IBM Qiskit / D-Wave)**
   ```bash
   cp .env.example .env
   # Edit .env and add your API tokens
   ```

## Usage

### Run QUBO solvers

- **VQE (Quantum)**
  ```bash
  python solvers/QUBO+QISKIT/solve_qubo_vqe.py <path_to_qubo_file>
  ```

- **QAOA**
  ```bash
  python solvers/QUBO+QISKIT/solve_qubo_qaoa.py <path_to_qubo_file>
  ```

- **Exact solver (Classical)**
  ```bash
  python solvers/QUBO+QISKIT/solve_qubo_exact.py <path_to_qubo_file>
  ```

- **ADMM optimizer**
  ```bash
  python solvers/QUBO+QISKIT/solve_qubo_admm.py <path_to_qubo_file>
  ```

- **D-Wave hybrid**
  ```bash
  python solvers/QUBO+D_Wave/solve_qubo_dwave_hybrid.py <path_to_qubo_file>
  ```

### Generate QUBO matrices

```bash
python matrix/scripts/QUBO_Matrix_generator.py --case-study "Case Study Name"
```

### Visualize results

```bash
python visualisations/generate_graph.py
python visualisations/generate_histogram.py
```

## Key features

- Multiple quantum algorithms: VQE, QAOA, ADMM
- Hybrid classical–quantum: D-Wave integration
- Classical baselines: GA, MILP for comparison
- QUBO formulation: efficient sparse matrix format
- Parameter tuning: automated hyperparameter optimization
- Solution validation: constraint checking and metrics
- Visualization tools: route plotting and performance analysis

## Supported problem variants

- Vehicle Routing Problem (VRP)
- Vehicle Routing Problem with Pickup and Delivery (VRPPD)
- Capacitated VRP (CVRP)
- VRP with Time Windows (VRPTW)

## Environment configuration

Create a `.env` file based on `.env.example`:

```dotenv
# IBM Qiskit (for quantum simulations)
QISKIT_IBM_TOKEN="your_token_here"

# D-Wave (for hybrid solvers)
DWAVE_API_TOKEN="your_token_here"
```

## Dependencies

Core dependencies include:

- `qiskit` — quantum computing framework
- `qiskit-optimization` — quantum optimization algorithms
- `qiskit-algorithms` — quantum algorithms
- `pyomo` — mathematical optimization
- `networkx` — graph algorithms
- `matplotlib` — visualization
- `numpy`, `scipy` — numerical computing

See `requirements.txt` for the full list.

## Testing and benchmarking

Includes multiple case studies for benchmarking:

- Simple verifiable instances
- Medium complexity problems
- Large-scale scenarios
- Infeasible test cases

Run solvers against different case studies to compare performance across algorithms.

## Results and metrics

Solvers output:

- **Optimal/best-found energy:** QUBO objective value
- **Execution time:** wall-clock time
- **Solution quality:** feasibility and constraint satisfaction
- **Backend info:** simulator vs. real quantum hardware (when applicable)

Results are printed to the console and can be visualized using the provided scripts.

## Quick tips

- For local development: use the exact solver for fast testing
- For quantum simulation: VQE and QAOA on local simulators work well for small instances
- For larger problems: consider D-Wave hybrid solvers
- For tuning: use `autotune_vrp_solver.py` to find good algorithm parameters

---

**Last updated:** December 2025  
**Status:** Active research project
