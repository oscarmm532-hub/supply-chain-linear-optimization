# Supply Chain Network Optimization (Linear Programming)

An Operations Research decision engine built with **Python**, **SciPy (HiGHS LP Solver)**, **Pandas**, and **Streamlit** that minimizes multi-plant production and freight costs subject to plant capacity limits, regional demand satisfaction, and fuel/disruption stress tests.

🚀 **Live Demo:** [Try the Supply Chain Optimizer Here](https://oscar-supply-chain.streamlit.app/)

## Optimization Architecture
```mermaid
flowchart LR
    A[Network Parameters<br/>Plant Capacities • Regional Demand] --> B[Cost Matrix Formulation<br/>Production + Freight $/Unit]
    B --> C[HiGHS Linear Solver<br/>Inequality & Equality Constraints]
    C --> D[Streamlit Decision Dashboard<br/>Shipment Plan & Savings vs. Baseline]
```

## Project Structure
* `src/optimizer.py` — Formulates the linear transportation-production problem ($A_{ub}x \le b_{ub}$, $A_{eq}x = b_{eq}$, $x \ge 0$), solves for global minimum cost via `scipy.optimize.linprog(..., method="highs")`, and benchmarks savings against a proportional capacity-allocation heuristic.
* `app.py` — Interactive Streamlit dashboard supporting real-time plant capacity outages, demand surges, freight multiplier stress tests, and capacity utilization charts.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Exact Global Optimization:** Uses the dual-simplex/interior-point **HiGHS** solver to guarantee globally optimal shipment matrices across 12 decision variables ($3 \text{ plants} \times 4 \text{ hubs}$).
* **Feasibility & Stress-Testing Guardrails:** Automatically detects network infeasibility when aggregate demand exceeds available capacity during simulated plant shutdowns.
* **Quantified Operational Savings:** Benchmarks the LP solution directly against a capacity-proportional baseline to quantify exact dollar and percentage cost reductions.
