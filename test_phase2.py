"""
test_phase2.py - Phase 2 pipeline integration test.

Runs two full CHRONOSOrchestrator scenarios (COVID from Wuhan,
Ebola from Nairobi) and prints a summary comparison table.

Safe for 8 GB RAM machines -- n_simulations=20, days=90 throughout.

Usage:
    python test_phase2.py
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import CHRONOSOrchestrator


def run_scenario_and_extract(orch: CHRONOSOrchestrator, pathogen: str, city: str) -> dict:
    """Run a scenario and return a flat summary dict."""
    result = orch.run_scenario(pathogen, city, n_simulations=20, days=90)
    cf     = result["counterfactual"]
    opt    = result["optimal_strategy"]["result"]
    return {
        "pathogen":         pathogen,
        "source_city":      city,
        "early_deaths":     cf["early_deaths"],
        "late_deaths":      cf["late_deaths"],
        "lives_saved":      cf["lives_saved"],
        "optimal_day":      opt["intervention_day"],
        "percent_reduction": cf["percent_reduction"],
        "recommendation":   result["optimal_strategy"]["recommendation"],
    }


def print_summary(s1: dict, s2: dict) -> None:
    """Print the formatted Phase 2 summary table."""
    bar = "=" * 48
    print(f"\n{bar}")
    print("CHRONOS PHASE 2 PIPELINE TEST")
    print(f"{bar}")

    for idx, s in enumerate([s1, s2], 1):
        print(f"\nScenario {idx}: {s['pathogen'].upper()} from {s['source_city']}")
        print(f"  Deaths (early intervention):  {s['early_deaths']:>14,.0f}")
        print(f"  Deaths (late intervention):   {s['late_deaths']:>14,.0f}")
        print(f"  Lives saved:                  {s['lives_saved']:>14,.0f}")
        print(f"  Optimal action day:           Day {s['optimal_day']}")
        print(f"  Reduction:                    {s['percent_reduction']:.1f}%")

    print(f"\n{'PHASE 2 COMPLETE':^48}")
    print(f"{bar}\n")


def main() -> None:
    print("[test_phase2] Starting Phase 2 integration test ...")
    print("[test_phase2] n_simulations=20, days=90 (8 GB RAM safe)\n")

    orch = CHRONOSOrchestrator()

    # Scenario 1: COVID from Wuhan
    print("\n" + "#" * 60)
    print("# SCENARIO 1: COVID-19 from Wuhan")
    print("#" * 60)
    s1 = run_scenario_and_extract(orch, "covid", "Wuhan")

    # Scenario 2: Ebola from Nairobi
    print("\n" + "#" * 60)
    print("# SCENARIO 2: Ebola from Nairobi")
    print("#" * 60)
    s2 = run_scenario_and_extract(orch, "ebola", "Nairobi")

    # Summary table
    print_summary(s1, s2)


if __name__ == "__main__":
    main()
