# ACO vs Genetic Algorithm: Comparative Analysis Dashboard

Nature Inspired Computing (NIC) project. This interactive dashboard, built with
**Plotly Dash**, compares **Ant Colony Optimization (ACO)** and a **Genetic Algorithm (GA)**
on the **Travelling Salesman Problem (TSP)**.
[
Dashbaord:(https://aco-vs-genetic-algorithm-1.onrender.com/)

## Problem
Given a set of cities, find the shortest closed tour that visits every city exactly once.
Cities are randomly generated from a seed, so every experiment is reproducible.

## Algorithms
| | ACO (Ant System) | GA |
|---|---|---|
| Representation | Ants build tours city by city | Permutation of cities |
| Key operators | Pheromone trails, 1/distance heuristic, evaporation, deposit | Tournament selection (k=3), order crossover (OX), inversion mutation, elitism (2) |
| Main parameters | alpha, beta, rho, Q | crossover rate, mutation rate |

Both algorithms share the same population size and number of iterations, so they perform
the same number of tour evaluations (a fair comparison).

## Dashboard features
- Adjustable problem size, seed, number of independent runs, shared budget, and algorithm parameters
- Summary table: best, mean, worst, standard deviation, iterations to converge, average runtime
- Wilcoxon rank-sum (Mann-Whitney U) test for statistical significance
- Convergence curves (mean ± std over runs)
- Box plot of final tour lengths
- Best tour found by each algorithm, drawn on the city map
- Runtime comparison

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:8050 and click **Run comparison**.

## Deployment
Start command: `gunicorn app:server` (a `Procfile` is included).

## Project structure
```
app.py            # algorithms + Dash dashboard
requirements.txt  # dependencies
Procfile          # start command for hosting platforms
screenshots/      # dashboard screenshots used in this README
```

## Results
_Add your final table and observations here after running the experiments._

## Tech stack
Python, NumPy, SciPy, Pandas, Plotly Dash
