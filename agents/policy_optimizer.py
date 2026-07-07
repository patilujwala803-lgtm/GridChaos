"""
PolicyOptimizer - Intervention timing sweep and optimal strategy finder.

Sweeps a range of NPI start days using GPUSimulationAgent.run_counterfactual,
ranks them by lives saved, and produces human-readable strategy recommendations.
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # type: ignore

import time
from typing import Optional


# Intervention start days tested in the sweep (days from outbreak start)
SWEEP_DAYS: list[int] = [0, 7, 14, 21, 30, 45, 60, 75, 90]
VACCINE_SPEEDS: list[float] = [0.1, 0.5, 1.0, 2.0]


class PolicyOptimizer:
    """
    Sweeps intervention timing and finds the optimal pandemic response strategy.

    Works with GPUSimulationAgent.run_counterfactual() to evaluate what happens
    when governments act on each of the SWEEP_DAYS.
    """

    def sweep_interventions(
        self,
        pathogen_profile: dict,
        mobility_graph: dict,
        days: int = 90,
        source_city: str = "Wuhan",
    ) -> list[dict]:
        """
        Test intervention start days and rank by lives saved.

        Runs run_counterfactual for each day in SWEEP_DAYS.
        The day-90 result is used as the "late response" baseline for
        computing lives_saved_vs_day90.

        Parameters
        ----------
        pathogen_profile : dict
            Output from PhylogeneticAgent.build_pathogen_profile().
        mobility_graph : dict
            Adjacency dict from MobilityAgent.to_adjacency_dict().
        days : int
            Simulation horizon (should match intervention day upper bound).
        source_city : str
            Outbreak origin city.

        Returns
        -------
        list[dict]
            Sorted descending by lives_saved_vs_day90.
            Each dict: intervention_day, mean_deaths, lives_saved_vs_day90.
        """
        # Lazy import to avoid circular dependency
        from agents.simulation_agent import GPUSimulationAgent

        gpu_sim = GPUSimulationAgent(
            mobility_graph=mobility_graph,
            pathogen_params={
                "R0":               pathogen_profile.get("estimated_r0",    2.5),
                "incubation_days":  pathogen_profile.get("incubation_days", 5),
                "infectious_days":  pathogen_profile.get("infectious_days", 10),
                "fatality_rate":    pathogen_profile.get("fatality_rate",   0.02),
            },
        )

        print(
            f"[PolicyOptimizer] Sweeping {len(SWEEP_DAYS)} intervention days "
            f"for '{pathogen_profile.get('pathogen_name', '?')}' ..."
        )

        # Pre-compute no-intervention mean deaths once (10 sims — very fast)
        no_interv_result = gpu_sim.run_counterfactual(
            pathogen_profile, mobility_graph,
            intervention_day=days + 1000,  # never triggers
            days=days, source_city=source_city,
        )
        no_interv_mean = no_interv_result["mean_total_deaths"]

        raw: list[dict] = []
        for day in SWEEP_DAYS:
            for v_speed in VACCINE_SPEEDS:
                result = gpu_sim.run_counterfactual(
                    pathogen_profile, mobility_graph,
                    intervention_day=day,
                    days=days, source_city=source_city,
                    _no_intervention_mean=no_interv_mean,
                    vaccine_rollout_speed=v_speed
                )
                raw.append({
                    "intervention_day":            day,
                    "vaccine_rollout_speed":       v_speed,
                    "mean_deaths":                 result["mean_total_deaths"],
                    "lives_saved_vs_no_intervention": result["lives_saved_vs_no_intervention"],
                })
                print(
                    f"  Day {day:>3} | V {v_speed:>3.1f}%: {result['mean_total_deaths']:>12,.0f} deaths  "
                    f"| saved {result['lives_saved_vs_no_intervention']:>12,.0f}"
                )

        # Compute lives_saved_vs_day90 using the day-90 result (0.1% vaccine baseline) as baseline
        late_result = next((r for r in raw if r["intervention_day"] == 90 and r["vaccine_rollout_speed"] == 0.1), raw[-1])
        late_deaths = late_result["mean_deaths"]

        sweep_results = sorted(
            [
                {
                    "intervention_day":   r["intervention_day"],
                    "vaccine_rollout_speed": r["vaccine_rollout_speed"],
                    "mean_deaths":        r["mean_deaths"],
                    "lives_saved_vs_day90": max(0.0, late_deaths - r["mean_deaths"]),
                }
                for r in raw
            ],
            key=lambda x: x["lives_saved_vs_day90"],
            reverse=True,
        )
        return sweep_results

    def find_optimal_strategy(
        self, sweep_results: list[dict]
    ) -> tuple[dict, str]:
        """
        Return the single best intervention timing and a plain-English
        recommendation string.

        Parameters
        ----------
        sweep_results : list[dict]
            Output from sweep_interventions (sorted by lives saved).

        Returns
        -------
        (optimal_result, recommendation_str) : tuple[dict, str]
        """
        best = sweep_results[0]
        late = next(
            (r for r in sweep_results if r["intervention_day"] == 90 and r["vaccine_rollout_speed"] == 0.1),
            sweep_results[-1],
        )

        day = best["intervention_day"]
        v_speed = best["vaccine_rollout_speed"]
        saved_M = best["lives_saved_vs_day90"] / 1_000_000

        if day == 0:
            actions = "immediate border closures, nationwide quarantine, emergency declaration"
        elif day <= 7:
            actions = "immediate border screening, mask mandate, school closure"
        elif day <= 21:
            actions = "targeted travel restrictions, contact tracing scale-up, mask advisory"
        elif day <= 45:
            actions = "regional lockdowns, healthcare surge preparation, public awareness"
        else:
            actions = "voluntary isolation, hospital capacity expansion, vaccine prioritisation"

        recommendation = (
            f"Optimal strategy: Begin intervention on Day {day} with vaccine rollout at {v_speed}% per day. "
            f"Projected deaths: {best['mean_deaths']:,.0f}. "
            f"Intervening on day {day} saves approximately {saved_M:.1f} million lives "
            f"compared to a day-90 response. "
            f"Recommended actions: {actions}."
        )
        return best, recommendation

    def build_counterfactual_comparison(
        self,
        pathogen_name: str,
        optimal_result: dict,
        late_result: dict,
    ) -> dict:
        """
        Build a structured comparison dict for the dashboard.

        Parameters
        ----------
        pathogen_name : str
            Pathogen identifier.
        optimal_result : dict
            Best intervention result from sweep_results.
        late_result : dict
            Day-90 (late) result from sweep_results.

        Returns
        -------
        dict
            pathogen_name, early_deaths, late_deaths, lives_saved,
            percent_reduction, recommendation_text.
        """
        early_deaths = optimal_result["mean_deaths"]
        late_deaths  = late_result["mean_deaths"]
        lives_saved  = max(0.0, late_deaths - early_deaths)
        pct = (lives_saved / max(late_deaths, 1)) * 100

        day = optimal_result["intervention_day"]
        recommendation_text = (
            f"Early intervention on day {day} reduces deaths by {pct:.1f}% "
            f"({lives_saved:,.0f} lives saved)."
        )
        return {
            "pathogen_name":      pathogen_name,
            "early_deaths":       early_deaths,
            "late_deaths":        late_deaths,
            "lives_saved":        lives_saved,
            "percent_reduction":  round(pct, 2),
            "recommendation_text": recommendation_text,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

    from agents.phylogenetic_agent import PhylogeneticAgent
    from agents.mobility_agent import MobilityAgent

    print("=" * 60)
    print("PolicyOptimizer -- full COVID sweep")
    print("=" * 60)

    phylo = PhylogeneticAgent()
    mob   = MobilityAgent()
    mob.build_sample_network()
    adj = mob.to_adjacency_dict()

    profile = phylo.build_pathogen_profile("covid")
    print(f"\nPathogen: {profile['pathogen_name']}  R0={profile['estimated_r0']}  CFR={profile['fatality_rate']}")

    optimizer = PolicyOptimizer()
    sweep = optimizer.sweep_interventions(profile, adj, days=90, source_city="Wuhan")

    best, recommendation = optimizer.find_optimal_strategy(sweep)
    late = next(r for r in sweep if r["intervention_day"] == 90 and r["vaccine_rollout_speed"] == 0.1)
    comparison = optimizer.build_counterfactual_comparison("covid", best, late)

    print(f"\n[Optimal] Day {best['intervention_day']} | {best['vaccine_rollout_speed']}% -> {best['mean_deaths']:,.0f} deaths")
    print(f"[Late]    Day {late['intervention_day']} | {late['vaccine_rollout_speed']}% -> {late['mean_deaths']:,.0f} deaths")
    print(f"\nRecommendation:\n  {recommendation}")
    print(f"\nLives saved : {comparison['lives_saved']:,.0f}")
    print(f"Reduction   : {comparison['percent_reduction']:.1f}%")
