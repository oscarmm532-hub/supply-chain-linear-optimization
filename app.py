import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from optimizer import get_network_parameters, solve_supply_chain_lp

st.set_page_config(
    page_title="Supply Chain Linear Optimizer", page_icon="🚚", layout="wide"
)

st.title("🚚 Supply Chain Network Optimization (Linear Programming)")
st.markdown(
    "Operations Research decision engine built with **Python**, **SciPy"
    " (HiGHS LP Solver)**, and **Streamlit** to minimize multi-plant"
    " production and freight costs under capacity and demand constraints."
)

plants, hubs, base_caps, _, base_dems, _ = get_network_parameters()

with st.sidebar:
  st.header("Network Constraints & Scenarios")
  st.subheader("1. Plant Production Capacities")
  cap_north = st.slider("Plant North Capacity", 0, 3000, int(base_caps[0]), 100)
  cap_central = st.slider("Plant Central Capacity", 0, 3000, int(base_caps[1]), 100)
  cap_south = st.slider("Plant South Capacity", 0, 3000, int(base_caps[2]), 100)

  st.subheader("2. Demand & Fuel Stress Test")
  demand_scale = st.slider("Regional Demand Multiplier", 0.70, 1.35, 1.00, 0.05)
  freight_mult = st.slider("Fuel / Freight Cost Multiplier", 0.80, 2.00, 1.00, 0.10)

capacities = np.array([cap_north, cap_central, cap_south], dtype=float)
demands = np.round(base_dems * demand_scale, 0)

res = solve_supply_chain_lp(capacities, demands, freight_multiplier=freight_mult)

if not res["feasible"]:
  st.error(res["message"])
  st.info(
      "Increase plant capacities or reduce the demand multiplier in the sidebar"
      " to restore network feasibility."
  )
else:
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Optimal Network Cost", f"${res['optimal_cost']:,.2f}")
  m2.metric("Proportional Baseline Cost", f"${res['naive_cost']:,.2f}")
  m3.metric(
      "LP Cost Reduction",
      f"${res['savings_usd']:,.2f}",
      f"-{res['savings_pct']:.2f}% vs. baseline",
  )
  m4.metric("Total Demand Fulfilled", f"{res['total_units']:,.0f} units")

  st.divider()

  col_left, col_right = st.columns([1.25, 1])

  with col_left:
    st.subheader("1. Optimal Shipment Allocation Matrix (Units)")
    st.dataframe(res["shipment_df"], use_container_width=True)

    st.subheader("2. Unit Total Cost Matrix (Production + Freight $)")
    st.dataframe(res["cost_df"], use_container_width=True)

  with col_right:
    st.subheader("3. Plant Capacity Utilization (%)")
    util_df = res["utilization_df"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=150)
    colors = [
        "#dc2626" if u >= 99.0 else "#2563eb" if u >= 50.0 else "#64748b"
        for u in util_df["Utilization_Pct"]
    ]
    bars = ax.bar(util_df["Plant"], util_df["Utilization_Pct"], color=colors, width=0.5)
    ax.axhline(100, color="#0f172a", linestyle="--", linewidth=1, label="Max Capacity (100%)")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Capacity Utilization (%)")
    ax.set_title("Production Load Balance Across Plants", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, units in zip(bars, util_df["Units_Produced"]):
      ax.text(
          bar.get_x() + bar.get_width() / 2,
          bar.get_height() + 2.5,
          f"{bar.get_height():.1f}%\n({int(units)} u)",
          ha="center",
          fontsize=8.5,
          fontweight="bold",
      )

    plt.tight_layout()
    st.pyplot(fig)
