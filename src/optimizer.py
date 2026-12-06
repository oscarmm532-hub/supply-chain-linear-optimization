import numpy as np
import pandas as pd
from scipy.optimize import linprog


def get_network_parameters():
  """Define la red logística de 3 plantas de producción y 4 centros regionales de demanda."""
  plants = ["Plant North", "Plant Central", "Plant South"]
  hubs = ["Hub Metro", "Hub Coastal", "Hub Highlands", "Hub Eastern"]

  base_capacities = np.array([1800.0, 2200.0, 1600.0])  # Unidades máximas
  production_costs = np.array([14.0, 12.5, 13.5])  # Costo unitario de fabricación ($)

  base_demands = np.array([1500.0, 1200.0, 1100.0, 900.0])  # Demanda requerida

  # Matriz de flete unitario ($ por unidad enviada desde planta i hasta hub j)
  shipping_costs = np.array([
      [4.5, 8.2, 6.0, 9.5],  # Plant North
      [5.2, 4.8, 3.9, 6.4],  # Plant Central
      [8.8, 4.1, 5.5, 4.6],  # Plant South
  ])

  return plants, hubs, base_capacities, production_costs, base_demands, shipping_costs


def solve_supply_chain_lp(
    capacities: np.ndarray,
    demands: np.ndarray,
    freight_multiplier: float = 1.0,
):
  """Resuelve el problema de transporte y producción mediante Programación Lineal (HiGHS)."""
  plants, hubs, _, prod_costs, _, ship_costs = get_network_parameters()
  n_plants = len(plants)
  n_hubs = len(hubs)

  total_capacity = float(np.sum(capacities))
  total_demand = float(np.sum(demands))

  if total_capacity < total_demand:
    return {
        "feasible": False,
        "message": (
            f"Infeasible network: Total Demand ({total_demand:,.0f} units) exceeds"
            f" available Plant Capacity ({total_capacity:,.0f} units)."
        ),
    }

  # Costo unitario total c_ij = costo de producción_i + flete_ij * multiplicador
  unit_total_cost = prod_costs[:, None] + (ship_costs * freight_multiplier)
  c = unit_total_cost.flatten()

  # Restricciones de capacidad por planta (A_ub @ x <= b_ub)
  A_ub = np.zeros((n_plants, n_plants * n_hubs))
  for i in range(n_plants):
    A_ub[i, i * n_hubs : (i + 1) * n_hubs] = 1.0
  b_ub = capacities

  # Restricciones de satisfacción exacta de demanda por hub (A_eq @ x == b_eq)
  A_eq = np.zeros((n_hubs, n_plants * n_hubs))
  for j in range(n_hubs):
    for i in range(n_plants):
      A_eq[j, i * n_hubs + j] = 1.0
  b_eq = demands

  bounds = [(0, None) for _ in range(n_plants * n_hubs)]

  result = linprog(
      c=c,
      A_ub=A_ub,
      b_ub=b_ub,
      A_eq=A_eq,
      b_eq=b_eq,
      bounds=bounds,
      method="highs",
  )

  if not result.success:
    return {"feasible": False, "message": f"Optimization failed: {result.message}"}

  shipment_matrix = result.x.reshape((n_plants, n_hubs))
  optimal_cost = float(result.fun)

  # Baseline heurístico: asignación proporcional a capacidad disponible (sin optimización global)
  cap_weights = capacities / total_capacity
  naive_matrix = np.outer(cap_weights, demands)
  naive_cost = float(np.sum(naive_matrix * unit_total_cost))

  savings_usd = naive_cost - optimal_cost
  savings_pct = (savings_usd / naive_cost) * 100.0 if naive_cost > 0 else 0.0

  shipment_df = pd.DataFrame(
      np.round(shipment_matrix, 1), index=plants, columns=hubs
  )
  cost_df = pd.DataFrame(
      np.round(unit_total_cost, 2), index=plants, columns=hubs
  )

  used_capacity = shipment_matrix.sum(axis=1)
  utilization_df = pd.DataFrame({
      "Plant": plants,
      "Capacity": capacities,
      "Units_Produced": np.round(used_capacity, 1),
      "Utilization_Pct": np.round(
          np.where(capacities > 0, (used_capacity / capacities) * 100.0, 0.0), 1
      ),
  })

  return {
      "feasible": True,
      "optimal_cost": optimal_cost,
      "naive_cost": naive_cost,
      "savings_usd": savings_usd,
      "savings_pct": savings_pct,
      "total_units": total_demand,
      "shipment_df": shipment_df,
      "cost_df": cost_df,
      "utilization_df": utilization_df,
  }


if __name__ == "__main__":
  _, _, caps, _, dems, _ = get_network_parameters()
  out = solve_supply_chain_lp(caps, dems, freight_multiplier=1.0)
  print(f"Optimal Cost: ${out['optimal_cost']:,.2f} | Naive Cost: ${out['naive_cost']:,.2f}")
  print(f"Net Savings: ${out['savings_usd']:,.2f} ({out['savings_pct']:.2f}%)\n")
  print("Optimal Shipment Matrix:\n", out["shipment_df"])
