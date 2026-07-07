"""
orchestrator.py - Central coordinator for all Chronos agents.

Two orchestrator classes:
  - Orchestrator         : original Phase 1 pipeline (preserved).
  - CHRONOSOrchestrator  : Phase 2 unified pipeline (new).
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # type: ignore

import json
from pathlib import Path
from typing import Optional

from agents.sentinel_agent import SentinelAgent
from agents.phylogenetic_agent import PhylogeneticAgent
from agents.mobility_agent import MobilityAgent
from agents.simulation_agent import SimulationAgent, GPUSimulationAgent
from agents.policy_optimizer import PolicyOptimizer
from agents.mutation_agent import MutationAgent


# ===========================================================================
# Orchestrator  (Phase 1 — preserved for backward compatibility)
# ===========================================================================

class Orchestrator:
    """
    Phase 1 coordinator. Kept for backward compatibility.
    Prefer CHRONOSOrchestrator for new work.
    """

    def __init__(self) -> None:
        print("[Orchestrator] Initialising agents ...")
        self.sentinel   = SentinelAgent()
        self.mobility   = MobilityAgent()
        self.phylo      = PhylogeneticAgent()
        self.optimizer: Optional[PolicyOptimizer] = None

        self.mobility_adj: dict = {}
        self.sim_result:   dict = {}
        self.gpu_result:   dict = {}

    def stage_surveillance(self) -> list[dict]:
        print("\n[Orchestrator] Stage 1 -- Surveillance")
        self.sentinel.run_once()
        high_risk = self.sentinel.get_high_risk_alerts(threshold=5)
        print(f"[Orchestrator] {len(high_risk)} high-risk alerts identified.")
        return high_risk

    def stage_mobility(self) -> dict:
        print("\n[Orchestrator] Stage 2 -- Mobility Network")
        self.mobility.build_sample_network()
        self.mobility_adj = self.mobility.to_adjacency_dict()
        return self.mobility_adj

    def stage_simulation(self, source_city: str = "Wuhan", R0: float = 2.5, days: int = 90) -> dict:
        print(f"\n[Orchestrator] Stage 3 -- CPU SEIR Simulation ({days} days from {source_city})")
        if not self.mobility_adj:
            self.stage_mobility()
        sim = SimulationAgent(
            mobility_graph=self.mobility_adj,
            pathogen_params={"R0": R0, "incubation_days": 5, "infectious_days": 10, "fatality_rate": 0.02},
        )
        self.sim_result = sim.run_timed(days=days, source_city=source_city)
        print(f"[Orchestrator] CPU sim done -- {self.sim_result['total_deaths']:,.0f} deaths in {self.sim_result['time_seconds']:.2f}s")
        return self.sim_result

    def run(self, source_city: str = "Wuhan", R0: float = 2.5, sim_days: int = 90,
            n_parallel_sims: int = 20, run_policy: bool = False) -> dict:
        print("\n" + "=" * 60)
        print("CHRONOS PHASE 1 PIPELINE")
        print("=" * 60)
        alerts       = self.stage_surveillance()
        mobility_adj = self.stage_mobility()
        sim_result   = self.stage_simulation(source_city=source_city, R0=R0, days=sim_days)
        return {
            "high_risk_alerts": len(alerts),
            "mobility_nodes":   self.mobility.graph.number_of_nodes(),
            "cpu_total_deaths": sim_result.get("total_deaths", 0),
            "cpu_time_seconds": sim_result.get("time_seconds", 0),
        }


# ===========================================================================
# CHRONOSOrchestrator  (Phase 2 — full five-agent pipeline)
# ===========================================================================

class CHRONOSOrchestrator:
    """
    Phase 2 unified pipeline connecting all five Chronos agents.

    Instantiation
    -------------
    Builds the mobility network on init so it is shared across all scenarios
    without being re-computed.

    run_scenario()
    --------------
    Five-step pipeline:
      1. PhylogeneticAgent.build_pathogen_profile()
      2. MobilityAgent.get_spread_path()
      3. GPUSimulationAgent.run_parallel()
      4. PolicyOptimizer.sweep_interventions()
      5. PolicyOptimizer.find_optimal_strategy() + build_counterfactual_comparison()
    """

    def __init__(self) -> None:
        print("[CHRONOS] Initialising all agents ...")

        self.sentinel  = SentinelAgent()
        self.phylo     = PhylogeneticAgent()
        self.mobility  = MobilityAgent()
        self.optimizer = PolicyOptimizer()
        self.mutation  = MutationAgent()

        # Build mobility graph once on init
        self.mobility.build_sample_network()
        self.mobility_adj: dict = self.mobility.to_adjacency_dict()

        # Shared simulation agents (no pathogen params needed at init for Phase 2)
        self.sim     = SimulationAgent(mobility_graph=self.mobility_adj)
        self.gpu_sim = GPUSimulationAgent(mobility_graph=self.mobility_adj)
        self.mutation.mobility_graph = self.mobility_adj

        print("[CHRONOS] All agents initialized.")

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def run_scenario(
        self,
        pathogen_name: str,
        source_city: str = "Wuhan",
        n_simulations: int = 50,
        days: int = 90,
    ) -> dict:
        """
        Run the complete five-step Chronos pipeline for a pathogen scenario.

        Parameters
        ----------
        pathogen_name : str
            Pathogen identifier (e.g. "covid", "ebola").
        source_city : str
            Outbreak origin city (must exist in mobility graph).
        n_simulations : int
            Parallel SEIR simulations in run_parallel step.
        days : int
            Simulation horizon in days.

        Returns
        -------
        dict
            pathogen_profile, spread_path, simulation_results,
            sweep_results, optimal_strategy, counterfactual.
        """
        print(f"\n{'='*60}")
        print(f"[CHRONOS] SCENARIO: {pathogen_name.upper()} from {source_city}")
        print(f"{'='*60}")

        # ----------------------------------------------------------
        # Step 1 — Pathogen profile
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 1/5 -- Pathogen profile ...")
        profile = self.phylo.build_pathogen_profile(pathogen_name)
        print(
            f"  Name      : {profile['pathogen_name']}\n"
            f"  R0        : {profile['estimated_r0']}\n"
            f"  CFR       : {profile['fatality_rate']}\n"
            f"  Risk      : {profile['risk_classification'].upper()}\n"
            f"  Immune esc: {profile['immune_escape']}"
        )

        # ----------------------------------------------------------
        # Step 2 — Spread path
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 2/5 -- Spread path {source_city} -> New York ...")
        try:
            spread_path = self.mobility.get_spread_path(source_city, "New York")
            print(f"  Path: {' -> '.join(spread_path)}")
        except Exception as exc:
            spread_path = [source_city, "New York"]
            print(f"  [WARN] Could not compute path: {exc}. Using direct route.")

        # ----------------------------------------------------------
        # Step 3 — Parallel simulations
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 3/5 -- Running {n_simulations} parallel SEIR ({days} days) ...")
        sim_results = self.gpu_sim.run_parallel(
            pathogen_profile=profile,
            mobility_graph=self.mobility_adj,
            n_simulations=n_simulations,
            days=days,
            source_city=source_city,
        )
        print(
            f"  Mean deaths : {sim_results['mean_total_deaths']:>12,.0f}\n"
            f"  Std deaths  : {sim_results['std_total_deaths']:>12,.0f}\n"
            f"  Peak day    : {sim_results['worst_case_peak_day']} (worst) / "
            f"{sim_results['best_case_peak_day']} (best)\n"
            f"  Time        : {sim_results['time_seconds']:.2f}s"
        )

        # ----------------------------------------------------------
        # Step 4 — Policy sweep
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 4/5 -- Intervention timing sweep ...")
        sweep_results = self.optimizer.sweep_interventions(
            pathogen_profile=profile,
            mobility_graph=self.mobility_adj,
            days=days,
            source_city=source_city,
        )
        print(f"  Tested {len(sweep_results)} intervention days.")

        # ----------------------------------------------------------
        # Step 5 — Optimal strategy
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 5/5 -- Finding optimal strategy ...")
        optimal, recommendation = self.optimizer.find_optimal_strategy(sweep_results)
        late = next(
            (r for r in sweep_results if r["intervention_day"] == 90),
            sweep_results[-1],
        )
        counterfactual = self.optimizer.build_counterfactual_comparison(
            pathogen_name, optimal, late
        )
        print(f"  {recommendation}")

        # ----------------------------------------------------------
        # Step 6 — Mutation Risk Scenarios
        # ----------------------------------------------------------
        print(f"\n[CHRONOS] Step 6/6 -- Evaluating mutation scenarios ...")
        mutation_scenarios = self.mutation.evaluate_scenarios(
            pathogen_profile=profile,
            source_city=source_city,
            days=days,
        )
        for sc in mutation_scenarios:
            print(f"  {sc['scenario_name']:<15}: Risk {sc['risk_score']}")

        return {
            "pathogen_profile":   profile,
            "spread_path":        spread_path,
            "simulation_results": sim_results,
            "sweep_results":      sweep_results,
            "optimal_strategy":   {"result": optimal, "recommendation": recommendation},
            "counterfactual":     counterfactual,
            "mutation_scenarios": mutation_scenarios,
        }

    def run_sentinel_check(self) -> list[dict]:
        """
        Run the WHO surveillance pipeline and return high-risk alerts.

        Returns
        -------
        list[dict]
            Alerts with risk_score >= 5.
        """
        print("\n[CHRONOS] Running WHO sentinel check ...")
        self.sentinel.run_once()
        high_risk = self.sentinel.get_high_risk_alerts(threshold=5)
        print(f"[CHRONOS] {len(high_risk)} high-risk alert(s) found.")
        return high_risk


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    orch = CHRONOSOrchestrator()
    result = orch.run_scenario("covid", "Wuhan", n_simulations=20, days=90)

    cf = result["counterfactual"]
    print(f"\n{'='*50}")
    print("SCENARIO COMPLETE")
    print(f"{'='*50}")
    print(f"  Early deaths : {cf['early_deaths']:>12,.0f}")
    print(f"  Late deaths  : {cf['late_deaths']:>12,.0f}")
    print(f"  Lives saved  : {cf['lives_saved']:>12,.0f}")
    print(f"  Reduction    : {cf['percent_reduction']:.1f}%")
    print(f"  {cf['recommendation_text']}")
