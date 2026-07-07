"""
verify_phase1.py — Local dev-mode verification script for Chronos Phase 1.

Safe to run on any machine with 8 GB RAM and no GPU.
Caps all heavy operations at conservative limits.

Usage:
    python verify_phase1.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Make sure project root is on path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.sentinel_agent import SentinelAgent
from agents.mobility_agent import MobilityAgent
from agents.simulation_agent import SimulationAgent, GPUSimulationAgent


def separator(label: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {label}")
    print("=" * width)


# ===========================================================================
# 1. SentinelAgent — WHO surveillance
# ===========================================================================

separator("STEP 1 — SentinelAgent: WHO Surveillance")
sentinel = SentinelAgent()
saved_count = sentinel.run_once()
print(f"\n[verify] WHO alerts saved to SQLite: {saved_count}")


# ===========================================================================
# 2. MobilityAgent — flight network
# ===========================================================================

separator("STEP 2 — MobilityAgent: Global Flight Network")
mob = MobilityAgent()
mob.build_sample_network()
adj = mob.to_adjacency_dict()

node_count = mob.graph.number_of_nodes()
edge_count = mob.graph.number_of_edges()
print(f"[verify] Nodes: {node_count}")
print(f"[verify] Edges: {edge_count}")


# ===========================================================================
# 3. SimulationAgent — CPU SEIR (90 days max)
# ===========================================================================

separator("STEP 3 — SimulationAgent: CPU SEIR (90 days, Wuhan)")
sim = SimulationAgent(
    mobility_graph=adj,
    pathogen_params={
        "R0":               2.5,
        "incubation_days":  5,
        "infectious_days": 10,
        "fatality_rate":    0.02,
    },
)
cpu_result = sim.run_timed(days=90, source_city="Wuhan")
cpu_deaths  = cpu_result["total_deaths"]
cpu_time    = cpu_result["time_seconds"]
print(f"[verify] Total deaths (90 days): {cpu_deaths:,.0f}")
print(f"[verify] Wall-clock time       : {cpu_time:.3f}s")


# ===========================================================================
# 4. GPUSimulationAgent — parallel SEIR (50 sims, 90 days, CPU fallback)
# ===========================================================================

separator("STEP 4 — GPUSimulationAgent: 50 parallel SEIR (90 days, CPU fallback)")
gpu_sim = GPUSimulationAgent(
    mobility_graph=adj,
    pathogen_params={
        "R0":               2.5,
        "incubation_days":  5,
        "infectious_days": 10,
        "fatality_rate":    0.02,
    },
)
gpu_result  = gpu_sim.run_parallel(n_simulations=50, days=90)
gpu_deaths  = gpu_result["mean_total_deaths"]
gpu_time    = gpu_result["time_seconds"]
print(f"[verify] Mean deaths (50 sims, 90 days): {gpu_deaths:,.0f}")
print(f"[verify] Wall-clock time               : {gpu_time:.3f}s")


# ===========================================================================
# Final summary
# ===========================================================================

print("\n")
print("=" * 45)
print("  PHASE 1 LOCAL VERIFY COMPLETE")
print("=" * 45)
print(f"  WHO Alerts saved             : {saved_count}")
print(f"  Mobility nodes               : {node_count}, edges: {edge_count}")
print(f"  CPU sim (90 days)            : {cpu_deaths:,.0f} deaths in {cpu_time:.1f}s")
print(f"  Parallel test (50 sims, CPU) : mean {gpu_deaths:,.0f} deaths in {gpu_time:.1f}s")
print("=" * 45)
print("  Ready to push to AMD Cloud for real benchmark.")
print("=" * 45 + "\n")
