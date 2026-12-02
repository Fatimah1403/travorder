# TravOrder

A genetic algorithm for the traveling salesman problem (TSP) built on a **distance-ranked chromosome**.
Instead of storing the tour itself, each gene stores *the rank of the next city among the cities not yet
visited, ordered by distance from the current city*. Every chromosome in range decodes to a valid tour, so
ordinary single-point crossover and single-gene mutation never need a repair step.

The repository contains the algorithm, a classical permutation GA to compare it with, a controlled
experiment (5,480 runs), 821 tests, and a results notebook and report.

**Contents:** [The idea](#the-idea) · [Results](#results) · [Quick start](#quick-start) ·
[Reproducing the experiments](#reproducing-the-experiments) · [Repository layout](#repository-layout) ·
[Testing](#testing) · [Limitations](#limitations) · [Next steps](#next-steps)

---

## The idea

A tour that starts at city 0 is described by *n − 1* genes. Gene *k* chooses among the cities still unvisited:
**1** means the closest one, **2** the second closest, and so on.

For five cities A to E, the tour A → B → C → E → D → A becomes the chromosome `[1, 2, 1, 1]`:

| Gene | At | Unvisited, nearest first | Next | Rank |
|---|---|---|---|---|
| 1 | A | B (1.02), D (1.49), C (2.33), E (2.56) | B | **1** |
| 2 | B | D (1.30), C (1.36), E (1.90) | C | **2** |
| 3 | C | E (1.12), D (1.65) | E | **1** |
| 4 | E | D (1.25) | D | **1** |

Properties used throughout the project (each is tested):

* **Valid by construction.** Gene *k* has bound *n − k*, so any in-range gene picks an existing unvisited city.
  Crossover and mutation keep genes in range, so every offspring is a tour.
* **A bijection.** Chromosomes and tours that start at city 0 correspond one to one: (n − 1)! of each.
* **Local meaning.** Low genes mean "go somewhere close". The all-ones chromosome is exactly the nearest-neighbour tour.
* **Coupled genes.** An early gene changes the current city and therefore the meaning of every later gene. This is the
  cost of the representation, and it shows up in the results.
* **Requirement.** Ranks need distinct pairwise distances; the instance generator guarantees this and the encoder rejects ties.

The full derivation, a worked example and an exhaustive check on five cities are in
[`notebooks/TravOrder_Results.ipynb`](notebooks/TravOrder_Results.ipynb).

## Results

Held-out evaluation: 10 random instances per size, 30 seeds each, **9,998 fitness evaluations per run** for every
stochastic method. Both genetic algorithms were tuned over the same grid on separate instances. Values are route length
divided by the nearest-neighbour route length on the same instance (below 1.0 is better than greedy), shown as
mean ± standard error across instances.

| Cities | Nearest neighbour | Random search | Permutation GA (OX + swap) | TravOrder |
|---:|---:|---:|---:|---:|
| 6 | 1.0000 | 0.9286 ± 0.0163 | 0.9286 ± 0.0163 | 0.9286 ± 0.0163 |
| 8 | 1.0000 | 0.9053 ± 0.0247 | 0.9078 ± 0.0244 | 0.9055 ± 0.0246 |
| 10 | 1.0000 | 0.9889 ± 0.0222 | 0.9350 ± 0.0201 | **0.9245 ± 0.0188** |
| 20 | 1.0000 | 1.5933 ± 0.0301 | 1.0450 ± 0.0184 | 1.0362 ± 0.0163 |
| 50 | 1.0000 | 2.9116 ± 0.0746 | **1.4850 ± 0.0324** | 1.6937 ± 0.0446 |
| 100 | 1.0000 | 4.5131 ± 0.0870 | **2.4213 ± 0.0413** | 3.0101 ± 0.0551 |

![Solution quality across problem sizes](results/full/analysis/solution_quality.png)

**What the data supports**

* **6 cities:** every method finds the optimum in every run; the size is uninformative.
* **8 and 10 cities:** TravOrder beats the permutation GA on 8 of 10 and 9 of 10 instances (sign-test p = 0.0078 and 0.0215).
  The margins are small (about 0.2 and 1 percentage points of the greedy tour length), and at 8 cities random search does
  just as well because 9,998 draws cover almost all 2,520 distinct tours. Only the 8-city result survives a correction for
  six comparisons.
* **20 cities:** the two GAs are indistinguishable (5 wins each).
* **50 and 100 cities:** the permutation GA is better on all 10 instances (p = 0.00195, the smallest value 10 instances allow),
  by 0.21 and 0.59 in relative cost. Neither GA beats nearest neighbour at these sizes within the budget, and the
  convergence curves are still falling when it runs out.
* **Why it falls behind:** a single TravOrder mutation rewrites about half of a tour's edges at every size, while a swap mutation changes
  about 4% of them at 100 cities (`experiments/edge_inheritance.py`, random parents). TravOrder's operators are far more disruptive on large tours.
* **Cost:** TravOrder is 2.2× slower per run than the permutation GA at 6 cities and 9.3× slower at 100, because decoding
  re-sorts the unvisited cities at every step.

**An important caveat.** TravOrder's selected mutation rate was 0.4, the top of the tuning grid, at every size from 8 cities up.
A follow-up check on the *tuning* instances (not the held-out ones) found that higher rates help substantially: relative cost
improved by about 0.05, 0.22 and 0.46 at 20, 50 and 100 cities when the rate went from 0.4 to its best value in {0.7, 1.0}.
The reported numbers follow the predeclared grid and stand as reported, but the 50- and 100-city gaps are probably overstated.
A full re-run with a wider grid is listed under [Next steps](#next-steps).

| Convergence, 10 cities | Convergence, 100 cities |
|---|---|
| ![10 cities](results/full/analysis/convergence_10.png) | ![100 cities](results/full/analysis/convergence_100.png) |

More tables (optimality gaps, success rates, running time, confidence intervals) and the diversity analysis are in the notebook
and in [`docs/TravOrder_Research_Report.md`](docs/TravOrder_Research_Report.md).

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Fatimah1403/travorder.git
cd travorder
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```python
import numpy as np

from travorder.baselines import nearest_neighbour
from travorder.problem import TspInstance
from travorder.solver import GAConfig, run_ga

instance = TspInstance.random_euclidean(20, np.random.default_rng(7))

config = GAConfig(population_size=100, max_evaluations=10_000, mutation_rate=0.7, seed=1)
result = run_ga(instance, config)

print("route:", result.best_route)
print("length:", round(result.best_cost, 3), "evaluations:", result.evaluations)
print("nearest neighbour:", round(nearest_neighbour(instance).best_cost, 3))
```

Encoding and decoding directly:

```python
from travorder.encoding import decode, encode

chromosome = encode(instance, list(result.best_route))   # n - 1 ranks
assert decode(instance, chromosome) == list(result.best_route)
```

## Reproducing the experiments

The results notebook needs Jupyter: `pip install -e ".[notebook]"`. In Google Colab it installs the package and downloads the results by itself.

```bash
python experiments/run_experiments.py --mode smoke     # seconds, to check the setup
python experiments/run_experiments.py --mode pilot     # about 11 seconds
python experiments/run_experiments.py --mode full      # about 2.4 hours on a laptop
python experiments/analyze_results.py results/full     # tables and figures
python experiments/check_grid_boundary.py              # mutation-rate check on tuning instances
python experiments/edge_inheritance.py                 # how much of a tour crossover and mutation preserve
```

The run refuses to overwrite an existing results folder, and `analyze_results.py` refuses to read one that is not marked complete.
The experiment settings, including every seed, are written to `manifest.json` next to the results.

## Repository layout

```text
src/travorder/
  problem.py         TspInstance: distance matrix, random Euclidean generator, route validation
  encoding.py        distance-ranked encode / decode, gene bounds
  operators.py       random chromosomes, single-point crossover, bounded mutation
  engine.py          evaluation, tournament selection, elitism, offspring creation
  solver.py          GAConfig, run_ga, result and per-generation statistics, stopping rules
  permutation_ga.py  baseline: order crossover + swap mutation, same budget accounting
  baselines.py       nearest neighbour, random search, brute force
  metrics.py         convergence, diversity and optimality-gap measures
  benchmark.py       instance sets (separate seed ranges for tuning and reporting), tuning
  experiments.py     controlled experiment runner and result records
  analysis.py        summaries, paired comparisons, exact sign test
experiments/         command-line scripts: run, analyse, grid-boundary check, edge inheritance
notebooks/           results and analysis notebook
docs/                research report
results/full/        figures, summary tables and the two follow-up analyses
tests/               821 tests
```

## Testing

```bash
python -m pytest -q
```

The 821 tests include:

* unit tests for every module;
* **property-based tests** (hypothesis): the encoding round-trips for arbitrary instances, operators never leave the valid space,
  the result histories are monotone and consistent;
* **exact tests** by exhaustive enumeration for small instances: bijection, mirror-tour structure, crossover and mutation distributions;
* **statistical tests** that compare operator behaviour with its exact probability;
* experiment tests for equal budgets, reproducibility, and held-out instance separation.

Several tests were checked by deliberately breaking the code and confirming the test fails.

## Limitations

* Both GAs start from random populations and use no local search (such as 2-opt), so neither competes with specialised TSP solvers.
* One evaluation budget (about 10,000) and one instance family (uniform points in the unit square) were used.
* TravOrder's tuning grid was too narrow at its upper end (see the caveat above).
* TravOrder's decoder is plain Python and about 2 to 9 times slower per evaluation than the permutation baseline.
* Optimal tours are known only up to 8 cities, so larger sizes are measured against nearest neighbour rather than the optimum.

## Next steps

1. Re-run the full experiment with the TravOrder mutation rate extended to {0.4, 0.7, 1.0} and, if 1.0 still wins, allow several genes to mutate per child.
2. Seed the initial population with the all-ones (nearest-neighbour) chromosome so the GA can never end worse than greedy.
3. Add 2-opt local search to both GAs and repeat the comparison.
4. Speed up decoding with a pre-sorted neighbour list per city.
5. Evaluate on TSPLIB and clustered instances.
