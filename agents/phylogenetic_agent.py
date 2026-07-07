"""
PhylogeneticAgent - Pathogen characterisation from synthetic genome data.

Uses synthetic DNA sequences for local dev/testing; designed to plug into
real GISAID sequence data in production (Phase 3).
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import hashlib

import numpy as np


class PhylogeneticAgent:
    """
    Estimates pathogen characteristics (R0, fatality rate, genome features)
    from synthetic genome sequences without requiring real GISAID access.

    Genome generation is deterministic (seeded) so profiles are reproducible
    across runs; immune_escape is seeded by the pathogen name hash so each
    pathogen gets a stable, unique value.
    """

    FATALITY_RATES: dict[str, float] = {
        "covid":     0.02,
        "influenza": 0.001,
        "ebola":     0.50,
        "sars":      0.10,
        "mers":      0.34,
    }

    BASES: list[str] = ["A", "T", "G", "C"]

    # ------------------------------------------------------------------
    # Genome generation
    # ------------------------------------------------------------------

    def generate_synthetic_genome(self, pathogen_name: str, seed: int = 42) -> str:
        """
        Generate a synthetic 1000-character DNA sequence string.

        Parameters
        ----------
        pathogen_name : str
            Used for logging only; *seed* controls the sequence.
        seed : int
            NumPy RNG seed for full reproducibility.

        Returns
        -------
        str
            1000-character string of A, T, G, C characters.
        """
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, 4, size=1000)
        sequence = "".join(self.BASES[int(i)] for i in indices)
        return sequence

    # ------------------------------------------------------------------
    # Parameter estimation
    # ------------------------------------------------------------------

    def estimate_r0(self, genome_string: str) -> float:
        """
        Estimate R0 from GC content.

        Formula: R0 = GC_ratio * 4.0 + 1.0, clamped to [1.2, 4.5].

        Parameters
        ----------
        genome_string : str
            DNA sequence string (A/T/G/C).

        Returns
        -------
        float
            Estimated basic reproduction number.
        """
        length = max(len(genome_string), 1)
        gc_count = genome_string.count("G") + genome_string.count("C")
        gc_ratio = gc_count / length
        r0 = gc_ratio * 4.0 + 1.0
        return float(np.clip(r0, 1.2, 4.5))

    def estimate_fatality_rate(self, pathogen_name: str) -> float:
        """
        Look up case fatality rate for known pathogens (case-insensitive).

        Parameters
        ----------
        pathogen_name : str
            Pathogen name. Partial substring matching is used so
            "covid-19" matches the "covid" key.

        Returns
        -------
        float
            Case fatality rate in the range [0, 1]. Defaults to 0.02.
        """
        key = pathogen_name.lower()
        for k, v in self.FATALITY_RATES.items():
            if k in key or key in k:
                return v
        return 0.02

    # ------------------------------------------------------------------
    # Profile builder
    # ------------------------------------------------------------------

    def build_pathogen_profile(self, pathogen_name: str) -> dict:
        """
        Build a complete, reproducible parameter profile for a pathogen.

        Parameters
        ----------
        pathogen_name : str
            Any string identifier for the pathogen.

        Returns
        -------
        dict
            Keys: pathogen_name, genome_length, gc_content, estimated_r0,
            fatality_rate, incubation_days, infectious_days,
            immune_escape, risk_classification.
        """
        genome = self.generate_synthetic_genome(pathogen_name, seed=42)
        gc_count = genome.count("G") + genome.count("C")
        gc_content = round(gc_count / len(genome), 4)
        estimated_r0 = round(self.estimate_r0(genome), 4)
        fatality_rate = self.estimate_fatality_rate(pathogen_name)

        # Immune escape: deterministic float in [0.1, 0.9] seeded by name
        name_seed = int(hashlib.md5(pathogen_name.lower().encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(name_seed % (2 ** 31))
        immune_escape = round(float(rng.uniform(0.1, 0.9)), 4)

        # Risk classification based on R0
        if estimated_r0 < 2.0:
            risk_classification = "low"
        elif estimated_r0 <= 3.0:
            risk_classification = "medium"
        else:
            risk_classification = "high"

        profile = {
            "pathogen_name":       pathogen_name,
            "genome_length":       len(genome),
            "gc_content":          gc_content,
            "estimated_r0":        estimated_r0,
            "fatality_rate":       fatality_rate,
            "incubation_days":     5,
            "infectious_days":     10,
            "immune_escape":       immune_escape,
            "risk_classification": risk_classification,
        }
        return profile


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent = PhylogeneticAgent()
    test_pathogens = ["covid", "ebola", "unknown_pathogen_x"]

    for name in test_pathogens:
        profile = agent.build_pathogen_profile(name)
        print(f"\n--- {name.upper()} ---")
        for k, v in profile.items():
            print(f"  {k:<22}: {v}")
    print()
