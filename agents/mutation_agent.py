"""
MutationAgent - Predicts mutation risks and runs mini-SEIR to evaluate impact.
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # type: ignore

from typing import Any
import copy

from agents.simulation_agent import GPUSimulationAgent


class MutationAgent:
    """
    Evaluates pathogen mutation risks by creating 3 scenarios based on the
    original pathogen profile, running a mini-SEIR simulation for 90 days,
    and calculating a risk score (1-10).
    """
    
    def __init__(self, mobility_graph: dict[str, dict[str, int]] | None = None):
        self.mobility_graph = mobility_graph or {}

    def generate_scenarios(self, pathogen_profile: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Generate three mutation scenarios from the base pathogen profile.
        
        Scenario A: Increased Transmissibility (R0 * 1.4, Fatality unchanged)
        Scenario B: Increased Lethality (R0 unchanged, Fatality * 1.6)
        Scenario C: Immune Escape (R0 * 1.2, existing immunity reduced by 60%)
        """
        scenarios = []

        # Scenario A: Increased Transmissibility
        profile_a = copy.deepcopy(pathogen_profile)
        profile_a["estimated_r0"] = round(profile_a.get("estimated_r0", 2.5) * 1.4, 4)
        scenarios.append({
            "name": "Scenario A",
            "description": "Increased Transmissibility",
            "profile": profile_a,
            "type": "transmissibility"
        })

        # Scenario B: Increased Lethality
        profile_b = copy.deepcopy(pathogen_profile)
        profile_b["fatality_rate"] = round(profile_b.get("fatality_rate", 0.02) * 1.6, 4)
        scenarios.append({
            "name": "Scenario B",
            "description": "Increased Lethality",
            "profile": profile_b,
            "type": "lethality"
        })

        # Scenario C: Immune Escape
        profile_c = copy.deepcopy(pathogen_profile)
        profile_c["estimated_r0"] = round(profile_c.get("estimated_r0", 2.5) * 1.2, 4)
        profile_c["immune_escape"] = round(min(profile_c.get("immune_escape", 0.0) + 0.6, 1.0), 4)
        scenarios.append({
            "name": "Scenario C",
            "description": "Immune Escape",
            "profile": profile_c,
            "type": "immune_escape"
        })
        
        return scenarios

    def evaluate_scenarios(
        self, 
        pathogen_profile: dict[str, Any], 
        source_city: str = "Wuhan", 
        days: int = 90
    ) -> list[dict[str, Any]]:
        """
        Evaluate scenarios using GPUSimulationAgent.
        """
        scenarios = self.generate_scenarios(pathogen_profile)
        sim = GPUSimulationAgent(mobility_graph=self.mobility_graph)
        
        results = []
        for sc in scenarios:
            res = sim.run_parallel(
                pathogen_profile=sc["profile"],
                mobility_graph=self.mobility_graph,
                n_simulations=10,
                days=days,
                source_city=source_city
            )
            
            r0 = sc["profile"]["estimated_r0"]
            cfr = sc["profile"]["fatality_rate"]
            
            base_r0_factor = (r0 / 2.5) * 3
            cfr_factor = (cfr / 0.02) * 2
            immune_factor = sc["profile"].get("immune_escape", 0.0) * 3
            
            risk_score = round(min(max(base_r0_factor + cfr_factor + immune_factor - 1.0, 1.0), 10.0), 1)

            results.append({
                "scenario_name": sc["name"],
                "description": sc["description"],
                "profile": sc["profile"],
                "peak_infected_day": res["worst_case_peak_day"],
                "mean_total_deaths": res["mean_total_deaths"],
                "risk_score": risk_score
            })
            
        return results

if __name__ == "__main__":
    from agents.mobility_agent import MobilityAgent
    from agents.phylogenetic_agent import PhylogeneticAgent
    
    phylo = PhylogeneticAgent()
    mob = MobilityAgent()
    mob.build_sample_network()
    
    agent = MutationAgent(mobility_graph=mob.to_adjacency_dict())
    profile = phylo.build_pathogen_profile("covid")
    
    results = agent.evaluate_scenarios(profile)
    for r in results:
        print(f"{r['scenario_name']} | Risk: {r['risk_score']} | Deaths: {r['mean_total_deaths']:,.0f}")
