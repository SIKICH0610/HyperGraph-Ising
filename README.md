# HyperGraph-Ising

Monte Carlo simulation of an Ising model on random uniform hypergraphs, studying how the time to reach a low-energy state grows with system size.

## What it does

1. **Builds a random hypergraph.** `UniformHypergraph(num_nodes, node_degree, edge_size)` assigns each node to `node_degree` hyperedges of size `edge_size`, shuffling the node–edge slots at random (built with [HyperNetX](https://github.com/pnnl/HyperNetX)).
2. **Places spins.** Every node starts with a random spin $s_i \in \{-1, +1\}$.
3. **Defines the energy.** Two nodes interact if they share a hyperedge. The local Hamiltonian of node $i$ is

   $$H_i = -\beta \sum_{j \sim i} s_i s_j \;-\; h\, s_i ,$$

   where $\beta$ is the interaction strength and $h$ the external field. The total energy is $\tfrac12 \sum_i H_i$.
4. **Runs Glauber dynamics.** At each step a random node is picked and flipped with the heat-bath probability $p = 1 / (1 + e^{\Delta E})$, where $\Delta E = -2H_i$ is the energy change of the flip. The energy is recorded at every step.
5. **Measures a mixing-time proxy.** For each run, the "mixing time" is the step at which the lowest energy of the run is reached. A run stops early once the energy has not changed for 50 consecutive steps.

## Experiments

`Repeat Simulation.py` runs the main experiment:

| Parameter | Value |
|---|---|
| Graph sizes | 20 to 1000 nodes, step 10 |
| Node degree / hyperedge size | 2 / 5 |
| $\beta$, $h$ | 1.5, 0 |
| Max steps per run | 30,000 |
| Runs per size | 30 |

It reports the mean and standard deviation of the mixing time at each size and plots them with error bars.

`main.py` also has `plot_mixing_times`, which compares several values of $\beta$ (1.5, 0.75, 0.5, 0.25) on the same plot.

`mixing_times.csv` holds results from an earlier, smaller run (sizes 20–500, two runs each). They show the time to the lowest energy growing roughly linearly with graph size, with large run-to-run variance.

## Files

| File | Contents |
|---|---|
| `main.py` | `UniformHypergraph` class: construction, Glauber dynamics, energy tracking, plots |
| `Repeat Simulation.py` | Repeated-run experiment over graph sizes, with mean ± std plot |
| `mixing_times.csv` | Saved results (graph size, run, mixing time) |

## Running

```bash
pip install hypernetx numpy pandas matplotlib
python "Repeat Simulation.py"
```

## Notes

- The "mixing time" here is a practical proxy (time to the lowest observed energy), not the formal total-variation mixing time.
- Interactions are pairwise between nodes that share a hyperedge (the clique expansion of the hypergraph), not a single $k$-body term per hyperedge.
- The total energy is recomputed in full at each step. Updating it with $\Delta E$ instead would make large runs much faster.
