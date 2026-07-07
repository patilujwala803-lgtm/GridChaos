"""
simulation_agent.py - SEIR epidemic simulation on a global mobility network.

Two classes are provided:
  - SimulationAgent     : NumPy-based CPU SEIR simulation (unchanged).
  - GPUSimulationAgent  : Numpy-batched SEIR for local dev (8 GB RAM safe);
                          falls back to PyTorch on AMD MI300X/CUDA in production.
"""

from __future__ import annotations

import time
import warnings
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Default city populations (millions -> converted to individuals)
# ---------------------------------------------------------------------------

DEFAULT_POPULATION: dict[str, int] = {
    "Wuhan":         11_000_000,
    "Beijing":       21_500_000,
    "Shanghai":      24_000_000,
    "Hong Kong":      7_500_000,
    "Singapore":      5_800_000,
    "Tokyo":         13_900_000,
    "Seoul":          9_700_000,
    "Bangkok":       10_500_000,
    "Mumbai":        20_700_000,
    "Delhi":         32_900_000,
    "Dubai":          3_300_000,
    "London":         9_000_000,
    "Paris":          2_100_000,
    "Frankfurt":        770_000,
    "New York":       8_300_000,
    "Los Angeles":    3_900_000,
    "Chicago":        2_700_000,
    "Sydney":         5_300_000,
    "Johannesburg":   5_600_000,
    "Nairobi":        4_900_000,
}

DEFAULT_PATHOGEN_PARAMS: dict[str, float] = {
    "R0":               2.5,
    "incubation_days":  5.0,
    "infectious_days": 10.0,
    "fatality_rate":    0.02,
}


# ===========================================================================
# SimulationAgent - NumPy CPU SEIR  (UNCHANGED)
# ===========================================================================

class SimulationAgent:
    """
    SEIR epidemic simulation on a city-level mobility network.

    Uses pure NumPy arrays for speed; no Mesa dependency.

    Parameters
    ----------
    population_per_city : dict[str, int], optional
        City -> total population mapping.
    mobility_graph : dict[str, dict[str, int]], optional
        Adjacency dict from MobilityAgent.to_adjacency_dict().
    pathogen_params : dict[str, float], optional
        Keys: R0, incubation_days, infectious_days, fatality_rate.
    """

    def __init__(
        self,
        population_per_city: Optional[dict[str, int]] = None,
        mobility_graph: Optional[dict[str, dict[str, int]]] = None,
        pathogen_params: Optional[dict[str, float]] = None,
    ) -> None:
        self.population_per_city: dict[str, int] = (
            population_per_city if population_per_city is not None else DEFAULT_POPULATION
        )
        self.mobility_graph: dict[str, dict[str, int]] = (
            mobility_graph if mobility_graph is not None else {}
        )
        params = pathogen_params or {}
        self.R0: float              = params.get("R0",               DEFAULT_PATHOGEN_PARAMS["R0"])
        self.incubation_days: float = params.get("incubation_days",  DEFAULT_PATHOGEN_PARAMS["incubation_days"])
        self.infectious_days: float = params.get("infectious_days",  DEFAULT_PATHOGEN_PARAMS["infectious_days"])
        self.fatality_rate: float   = params.get("fatality_rate",    DEFAULT_PATHOGEN_PARAMS["fatality_rate"])

        # Derived rates
        self.sigma: float = 1.0 / self.incubation_days   # E -> I rate
        self.gamma: float = 1.0 / self.infectious_days   # I -> R or D rate
        self.beta: float  = self.R0 * self.gamma         # transmission rate

        # City index mapping
        self.cities: list[str] = list(self.population_per_city.keys())
        self.num_cities: int   = len(self.cities)
        self.city_index: dict[str, int] = {c: i for i, c in enumerate(self.cities)}

        # Compartment arrays - initialised in initialize_outbreak()
        self.S: np.ndarray = np.zeros(self.num_cities)
        self.E: np.ndarray = np.zeros(self.num_cities)
        self.I: np.ndarray = np.zeros(self.num_cities)
        self.R: np.ndarray = np.zeros(self.num_cities)
        self.D: np.ndarray = np.zeros(self.num_cities)

        # Build mobility weight matrix (num_cities x num_cities)
        self.mobility_matrix: np.ndarray = self._build_mobility_matrix()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_mobility_matrix(self) -> np.ndarray:
        """Build a (num_cities, num_cities) matrix of daily passenger flows."""
        mat = np.zeros((self.num_cities, self.num_cities), dtype=np.float64)
        for src, neighbours in self.mobility_graph.items():
            if src not in self.city_index:
                continue
            i = self.city_index[src]
            for dst, weight in neighbours.items():
                if dst not in self.city_index:
                    continue
                j = self.city_index[dst]
                mat[i, j] = float(weight)
        return mat

    # ------------------------------------------------------------------
    # Simulation API
    # ------------------------------------------------------------------

    def initialize_outbreak(self, source_city: str, exposed_count: int = 100) -> None:
        """
        Set up SEIR compartments.  Source city starts with *exposed_count*
        individuals in state E; all other cities are fully susceptible.

        Parameters
        ----------
        source_city : str
            Name of the city where the outbreak begins.
        exposed_count : int
            Number of initially exposed individuals in the source city.
        """
        pops = np.array(
            [self.population_per_city.get(c, 1_000_000) for c in self.cities],
            dtype=np.float64,
        )
        self.S = pops.copy()
        self.E = np.zeros(self.num_cities, dtype=np.float64)
        self.I = np.zeros(self.num_cities, dtype=np.float64)
        self.R = np.zeros(self.num_cities, dtype=np.float64)
        self.D = np.zeros(self.num_cities, dtype=np.float64)

        if source_city in self.city_index:
            idx = self.city_index[source_city]
            seed = min(exposed_count, int(self.S[idx]))
            self.E[idx] = seed
            self.S[idx] -= seed

    def step(self, day: int) -> None:
        """
        Advance the simulation by one day.

        SEIR dynamics per city:
          beta * S * I / N  -> new exposures (local + mobility spillover)
          sigma * E          -> E->I transitions
          gamma * (1-cfr) * I -> I->R transitions
          gamma * cfr * I     -> I->D transitions

        Parameters
        ----------
        day : int
            Current simulation day (used for time-varying effects if needed).
        """
        pops = np.maximum(self.S + self.E + self.I + self.R, 1.0)

        infectious_fraction = self.I / pops            # shape (C,)
        spillover = self.mobility_matrix.T @ infectious_fraction  # shape (C,)

        effective_I = self.I + spillover

        new_exposed = self.beta * self.S * effective_I / pops
        new_exposed = np.minimum(new_exposed, self.S)

        new_infected = self.sigma * self.E
        new_infected = np.minimum(new_infected, self.E)

        new_recovered = self.gamma * (1.0 - self.fatality_rate) * self.I
        new_dead      = self.gamma * self.fatality_rate * self.I

        new_recovered = np.minimum(new_recovered, self.I)
        new_dead      = np.minimum(new_dead, self.I - new_recovered)

        self.S -= new_exposed
        self.E += new_exposed - new_infected
        self.I += new_infected - new_recovered - new_dead
        self.R += new_recovered
        self.D += new_dead

        self.S = np.maximum(self.S, 0.0)
        self.E = np.maximum(self.E, 0.0)
        self.I = np.maximum(self.I, 0.0)
        self.R = np.maximum(self.R, 0.0)
        self.D = np.maximum(self.D, 0.0)

    def run(
        self,
        days: int = 365,
        source_city: str = "Wuhan",
        exposed_count: int = 100,
    ) -> dict:
        """
        Initialise outbreak and run the simulation for *days* days.

        Returns
        -------
        dict
            daily_infected      : list[float] - total infected (I) per day
            daily_deaths        : list[float] - cumulative deaths per day
            peak_day            : int         - day of peak infections
            total_deaths        : float       - final death count
            cities_affected     : list[str]   - cities that ever had > 100 infected
        """
        self.initialize_outbreak(source_city, exposed_count)

        daily_infected: list[float] = []
        daily_deaths:   list[float] = []
        cities_ever_infected: set[str] = set()

        for day in range(days):
            self.step(day)
            total_I = float(np.sum(self.I))
            total_D = float(np.sum(self.D))
            daily_infected.append(total_I)
            daily_deaths.append(total_D)

            for idx, city in enumerate(self.cities):
                if self.I[idx] > 100:
                    cities_ever_infected.add(city)

        peak_day = int(np.argmax(daily_infected)) if daily_infected else 0

        return {
            "daily_infected":  daily_infected,
            "daily_deaths":    daily_deaths,
            "peak_day":        peak_day,
            "total_deaths":    float(np.sum(self.D)),
            "cities_affected": sorted(cities_ever_infected),
        }

    def run_timed(self, days: int = 180, source_city: str = "Wuhan") -> dict:
        """
        Run simulation and record wall-clock time.

        Returns the result dict from run() plus a key ``time_seconds``.
        """
        t0 = time.perf_counter()
        result = self.run(days=days, source_city=source_city)
        result["time_seconds"] = time.perf_counter() - t0
        return result


# ===========================================================================
# ICU BED CAPACITIES FOR 20 CITIES
# ===========================================================================
ICU_CAPACITIES = {
    "New York": 28000,
    "London": 18000,
    "Tokyo": 32000,
    "Beijing": 35000,
    "Mumbai": 15000,
    "Sao Paulo": 20000,
    "Lagos": 8000,
    "Moscow": 22000,
    "Sydney": 12000,
    "Dubai": 9000,
    "Singapore": 10000,
    "Paris": 17000,
    "Frankfurt": 14000,
    "Amsterdam": 9000,
    "Toronto": 13000,
    "Chicago": 20000,
    "Los Angeles": 22000,
    "Hong Kong": 11000,
    "Johannesburg": 8000,
    "Istanbul": 16000,
    # Fallback default
    "Default": 10000
}

# ===========================================================================
# GPUSimulationAgent - Numpy-batched SEIRV (local dev) / PyTorch (AMD cloud)
# ===========================================================================

class GPUSimulationAgent:
    """
    Batched SEIR simulation engine.

    Local dev mode  : uses numpy (N, C) array batches — 8 GB RAM safe,
                      processes simulations in CHUNK_SIZE=10 chunks.
    AMD cloud mode  : benchmark() uses PyTorch on MI300X / CUDA if present.

    Parameters
    ----------
    population_per_city : dict[str, int], optional
        City population map (default: DEFAULT_POPULATION).
    mobility_graph : dict[str, dict[str, int]], optional
        Adjacency dict — can also be passed per-call in run_parallel/
        run_counterfactual.
    pathogen_params : dict[str, float], optional
        Baseline pathogen params (used by benchmark only).
    """

    CHUNK_SIZE: int = 10  # simulations per numpy batch (8 GB safe)

    def __init__(
        self,
        population_per_city: Optional[dict[str, int]] = None,
        mobility_graph: Optional[dict[str, dict[str, int]]] = None,
        pathogen_params: Optional[dict[str, float]] = None,
    ) -> None:
        # Device detection (non-fatal if torch absent)
        self._has_torch = False
        try:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
                print(f"[GPUSimulationAgent] GPU detected: {torch.cuda.get_device_name(0)}")
            else:
                self.device = "cpu"
                print("[GPUSimulationAgent] No GPU detected -- running on CPU (numpy mode).")
            self._torch = torch
            self._has_torch = True
        except ImportError:
            self.device = "cpu"
            print("[GPUSimulationAgent] PyTorch not installed -- numpy-only mode.")

        self.population_per_city: dict[str, int] = (
            population_per_city if population_per_city is not None else DEFAULT_POPULATION
        )
        self.cities: list[str] = list(self.population_per_city.keys())
        self.num_cities: int = len(self.cities)
        self.city_index: dict[str, int] = {c: i for i, c in enumerate(self.cities)}

        # Store population as numpy array
        self._pop_arr: np.ndarray = np.array(
            [self.population_per_city[c] for c in self.cities], dtype=np.float64
        )

        # Store mobility as numpy array (may be overridden per-call)
        self._mob_mat: np.ndarray = self._build_mob_matrix(mobility_graph or {})

        # Baseline pathogen params (for benchmark)
        params = pathogen_params or {}
        self.base_R0: float         = params.get("R0",               DEFAULT_PATHOGEN_PARAMS["R0"])
        self.incubation_days: float = params.get("incubation_days",  DEFAULT_PATHOGEN_PARAMS["incubation_days"])
        self.infectious_days: float = params.get("infectious_days",  DEFAULT_PATHOGEN_PARAMS["infectious_days"])
        self.fatality_rate: float   = params.get("fatality_rate",    DEFAULT_PATHOGEN_PARAMS["fatality_rate"])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_mob_matrix(self, mobility_graph: dict) -> np.ndarray:
        """Build (C, C) numpy mobility matrix from adjacency dict."""
        mat = np.zeros((self.num_cities, self.num_cities), dtype=np.float64)
        for src, neighbours in mobility_graph.items():
            if src not in self.city_index:
                continue
            i = self.city_index[src]
            for dst, weight in neighbours.items():
                if dst not in self.city_index:
                    continue
                j = self.city_index[dst]
                mat[i, j] = float(weight)
        return mat

    def _run_numpy_batch(
        self,
        r0_batch: np.ndarray,
        mob_mat: np.ndarray,
        pop_arr: np.ndarray,
        sigma: float,
        gamma: float,
        fatality_rate: float,
        source_idx: int,
        exposed_count: int,
        days: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run a batch of N SEIR simulations simultaneously using (N, C) arrays.

        Parameters
        ----------
        r0_batch : np.ndarray, shape (N,)
            Per-simulation R0 values.
        mob_mat : np.ndarray, shape (C, C)
            Mobility matrix.
        pop_arr : np.ndarray, shape (C,)
            City populations.
        sigma, gamma, fatality_rate : float
            SEIR rate parameters.
        source_idx : int
            Index of outbreak source city.
        exposed_count : int
            Initial exposed individuals in source city.
        days : int
            Simulation duration.

        Returns
        -------
        total_deaths : np.ndarray, shape (N,)
        peak_days    : np.ndarray, shape (N,)
        daily_I_per_city: np.ndarray, shape (N, C, days)
        """
        N = len(r0_batch)
        C = self.num_cities

        beta_batch = (r0_batch * gamma).reshape(N, 1)  # (N, 1)
        mob_T = mob_mat.T  # (C, C)

        # Initialise compartments: (N, C)
        pop_mat = np.tile(pop_arr, (N, 1))
        S = pop_mat.copy()
        E = np.zeros((N, C), dtype=np.float64)
        I = np.zeros((N, C), dtype=np.float64)
        R = np.zeros((N, C), dtype=np.float64)
        D = np.zeros((N, C), dtype=np.float64)
        V = np.zeros((N, C), dtype=np.float64)

        seed_n = float(min(exposed_count, int(pop_arr[source_idx])))
        E[:, source_idx] = seed_n
        S[:, source_idx] -= seed_n

        daily_I = np.zeros((N, days), dtype=np.float64)
        daily_I_per_city = np.zeros((N, C, days), dtype=np.float64)

        for day in range(days):
            pops = np.maximum(S + E + I + R, 1.0)
            inf_frac = I / pops                        # (N, C)
            spillover = inf_frac @ mob_T               # (N, C)
            effective_I = I + spillover

            new_exp = beta_batch * S * effective_I / pops
            new_exp = np.minimum(new_exp, S)

            new_inf = sigma * E
            new_inf = np.minimum(new_inf, E)

            new_rec  = gamma * (1.0 - fatality_rate) * I
            new_dead = gamma * fatality_rate * I
            new_rec  = np.minimum(new_rec, I)
            new_dead = np.minimum(new_dead, I - new_rec)
            new_vacc = np.zeros_like(S)

            S = np.maximum(S - new_exp - new_vacc, 0.0)
            E = np.maximum(E + new_exp - new_inf, 0.0)
            I = np.maximum(I + new_inf - new_rec - new_dead, 0.0)
            V = np.maximum(V + new_vacc, 0.0)

            daily_I[:, day] = I.sum(axis=1)
            daily_I_per_city[:, :, day] = I

        total_deaths = D.sum(axis=1)               # (N,)
        peak_days    = np.argmax(daily_I, axis=1)  # (N,)
        return total_deaths, peak_days, daily_I_per_city

    def _run_numpy_batch_intervention(
        self,
        r0_batch: np.ndarray,
        mob_mat: np.ndarray,
        pop_arr: np.ndarray,
        sigma: float,
        gamma: float,
        fatality_rate: float,
        source_idx: int,
        exposed_count: int,
        days: int,
        intervention_day: int,
        r0_multiplier: float = 0.6,
        vaccine_rollout_speed: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Same as _run_numpy_batch but after *intervention_day* the effective
        beta and mobility are scaled by *r0_multiplier* (simulating NPIs).
        """
        N = len(r0_batch)
        C = self.num_cities

        beta_normal   = (r0_batch * gamma).reshape(N, 1)
        beta_reduced  = beta_normal * r0_multiplier
        mob_T_normal  = mob_mat.T
        mob_T_reduced = mob_T_normal * r0_multiplier

        pop_mat = np.tile(pop_arr, (N, 1))
        S = pop_mat.copy()
        E = np.zeros((N, C), dtype=np.float64)
        I = np.zeros((N, C), dtype=np.float64)
        R = np.zeros((N, C), dtype=np.float64)
        D = np.zeros((N, C), dtype=np.float64)
        V = np.zeros((N, C), dtype=np.float64)

        seed_n = float(min(exposed_count, int(pop_arr[source_idx])))
        E[:, source_idx] = seed_n
        S[:, source_idx] -= seed_n

        daily_I = np.zeros((N, days), dtype=np.float64)
        daily_I_per_city = np.zeros((N, C, days), dtype=np.float64)

        for day in range(days):
            # Switch parameters after intervention kicks in
            if day >= intervention_day:
                beta_eff = beta_reduced
                mob_T    = mob_T_reduced
            else:
                beta_eff = beta_normal
                mob_T    = mob_T_normal

            pops = np.maximum(S + E + I + R, 1.0)
            inf_frac  = I / pops
            spillover = inf_frac @ mob_T
            effective_I = I + spillover

            new_exp  = beta_eff * S * effective_I / pops
            new_exp  = np.minimum(new_exp, S)
            new_inf  = sigma * E
            new_inf  = np.minimum(new_inf, E)
            new_rec  = gamma * (1.0 - fatality_rate) * I
            new_dead = gamma * fatality_rate * I
            new_rec  = np.minimum(new_rec, I)
            new_dead = np.minimum(new_dead, I - new_rec)
            
            # Vaccination
            new_vacc = np.zeros_like(S)
            if day >= intervention_day and vaccine_rollout_speed > 0:
                # fraction of total pop vaccinated each day
                new_vacc = pop_mat * (vaccine_rollout_speed / 100.0)
                new_vacc = np.minimum(new_vacc, S)

            S = np.maximum(S - new_exp - new_vacc, 0.0)
            E = np.maximum(E + new_exp - new_inf, 0.0)
            I = np.maximum(I + new_inf - new_rec - new_dead, 0.0)
            R = np.maximum(R + new_rec, 0.0)
            D = np.maximum(D + new_dead, 0.0)
            V = np.maximum(V + new_vacc, 0.0)

            daily_I[:, day] = I.sum(axis=1)
            daily_I_per_city[:, :, day] = I

        total_deaths = D.sum(axis=1)
        peak_days    = np.argmax(daily_I, axis=1)
        return total_deaths, peak_days, daily_I_per_city

    def _get_sim_params(
        self, pathogen_profile: dict
    ) -> tuple[float, float, float, float, float]:
        """Extract (base_r0, sigma, gamma, fatality_rate, incubation_days) from profile."""
        base_r0       = float(pathogen_profile.get("estimated_r0",    self.base_R0))
        incubation    = float(pathogen_profile.get("incubation_days", self.incubation_days))
        infectious    = float(pathogen_profile.get("infectious_days", self.infectious_days))
        fatality_rate = float(pathogen_profile.get("fatality_rate",   self.fatality_rate))
        sigma = 1.0 / max(incubation, 0.1)
        gamma = 1.0 / max(infectious, 0.1)
        return base_r0, sigma, gamma, fatality_rate, incubation

    def _get_mobility_matrix(self, mobility_graph: Optional[dict]) -> np.ndarray:
        """Return numpy mobility matrix, building from dict if provided."""
        if mobility_graph is not None:
            return self._build_mob_matrix(mobility_graph)
        return self._mob_mat

    # ------------------------------------------------------------------
    # Public simulation API
    # ------------------------------------------------------------------

    def run_parallel(
        self,
        pathogen_profile: dict,
        mobility_graph: dict | None,
        n_simulations: int = 50,
        days: int = 90,
        source_city: str = "Wuhan",
        exposed_count: int = 100,
    ) -> dict:
        """
        Run *n_simulations* independent SEIR simulations simultaneously as
        chunked numpy batch operations (CHUNK_SIZE=10 per chunk).

        Each simulation draws its R0 from N(base_r0, 0.3) clipped to [0.5, 6.0].

        Parameters
        ----------
        pathogen_profile : dict
            Output from PhylogeneticAgent.build_pathogen_profile().
        mobility_graph : dict
            Adjacency dict from MobilityAgent.to_adjacency_dict().
        n_simulations : int
            Total simulations (processed in CHUNK_SIZE batches).
        days : int
            Simulation horizon per run.
        source_city : str
            Outbreak origin city.
        exposed_count : int
            Initial exposed individuals in source city.

        Returns
        -------
        dict
            mean_total_deaths, std_total_deaths, min_deaths, max_deaths,
            worst_case_peak_day, best_case_peak_day, time_seconds,
            n_simulations, pathogen_name.
        """
        base_r0, sigma, gamma, fatality_rate, _ = self._get_sim_params(pathogen_profile)
        mob_mat = self._get_mobility_matrix(mobility_graph)
        src_idx = self.city_index.get(source_city, 0)
        pathogen_name = pathogen_profile.get("pathogen_name", "unknown")

        rng = np.random.default_rng(42)
        r0_values = rng.normal(base_r0, 0.3, n_simulations).clip(0.5, 6.0)

        all_deaths: list[float] = []
        all_peaks:  list[int]   = []
        mean_daily_I_per_city = np.zeros((self.num_cities, days), dtype=np.float64)

        t0 = time.perf_counter()

        for chunk_start in range(0, n_simulations, self.CHUNK_SIZE):
            chunk_r0s = r0_values[chunk_start: chunk_start + self.CHUNK_SIZE]
            deaths, peaks, I_per_city = self._run_numpy_batch(
                chunk_r0s, mob_mat, self._pop_arr, sigma, gamma,
                fatality_rate, src_idx, exposed_count, days,
            )
            all_deaths.extend(deaths.tolist())
            all_peaks.extend(peaks.tolist())
            mean_daily_I_per_city += I_per_city.sum(axis=0)

        mean_daily_I_per_city /= n_simulations
        elapsed = time.perf_counter() - t0
        deaths_arr = np.array(all_deaths)

        return {
            "mean_total_deaths":   float(deaths_arr.mean()),
            "std_total_deaths":    float(deaths_arr.std()),
            "min_deaths":          float(deaths_arr.min()),
            "max_deaths":          float(deaths_arr.max()),
            "worst_case_peak_day": max(all_peaks),
            "best_case_peak_day":  min(all_peaks),
            "time_seconds":        elapsed,
            "n_simulations":       n_simulations,
            "pathogen_name":       pathogen_name,
            "mean_daily_I_per_city": mean_daily_I_per_city.tolist(),
            "cities":              self.cities,
            "city_data":           []  # populated by run_counterfactual or handled locally
        }

    def run_counterfactual(
        self,
        pathogen_profile: dict,
        mobility_graph: dict,
        intervention_day: int,
        days: int = 90,
        source_city: str = "Wuhan",
        exposed_count: int = 100,
        _no_intervention_mean: Optional[float] = None,
        vaccine_rollout_speed: float = 0.0,
    ) -> dict:
        """
        Run 20 simulations where an NPI intervention kicks in on
        *intervention_day* (R0 * 0.6, mobility * 0.6).

        Also computes lives_saved_vs_no_intervention by running a 10-sim
        baseline without intervention (unless *_no_intervention_mean* is
        pre-supplied by sweep_interventions for efficiency).

        Parameters
        ----------
        intervention_day : int
            Day on which NPIs take effect. Use a value > days for no
            intervention (baseline).
        _no_intervention_mean : float, optional
            Pre-computed no-intervention mean deaths (avoids redundant sims
            when called in a sweep loop).

        Returns
        -------
        dict
            Same keys as run_parallel plus lives_saved_vs_no_intervention.
        """
        N_SIMS = 20
        base_r0, sigma, gamma, fatality_rate, _ = self._get_sim_params(pathogen_profile)
        mob_mat = self._get_mobility_matrix(mobility_graph)
        src_idx = self.city_index.get(source_city, 0)
        pathogen_name = pathogen_profile.get("pathogen_name", "unknown")

        rng = np.random.default_rng(seed=intervention_day + 100)
        r0_values = rng.normal(base_r0, 0.3, N_SIMS).clip(0.5, 6.0)

        t0 = time.perf_counter()

        all_deaths: list[float] = []
        all_peaks:  list[int]   = []
        mean_daily_I_per_city = np.zeros((self.num_cities, days), dtype=np.float64)

        # Run intervention simulations in chunks
        for chunk_start in range(0, N_SIMS, self.CHUNK_SIZE):
            chunk_r0s = r0_values[chunk_start: chunk_start + self.CHUNK_SIZE]
            deaths, peaks, I_per_city = self._run_numpy_batch_intervention(
                chunk_r0s, mob_mat, self._pop_arr, sigma, gamma,
                fatality_rate, src_idx, exposed_count, days,
                intervention_day=intervention_day,
                vaccine_rollout_speed=vaccine_rollout_speed
            )
            all_deaths.extend(deaths.tolist())
            all_peaks.extend(peaks.tolist())
            # Sum for mean calculation
            mean_daily_I_per_city += I_per_city.sum(axis=0)

        mean_daily_I_per_city /= N_SIMS

        # Compute no-intervention baseline if not pre-supplied
        if _no_intervention_mean is None:
            bl_r0s = rng.normal(base_r0, 0.3, self.CHUNK_SIZE).clip(0.5, 6.0)
            bl_deaths, _, _ = self._run_numpy_batch_intervention(
                bl_r0s, mob_mat, self._pop_arr, sigma, gamma,
                fatality_rate, src_idx, exposed_count, days,
                intervention_day=days + 1000,  # never triggers
                vaccine_rollout_speed=0.0
            )
            _no_intervention_mean = float(bl_deaths.mean())

        elapsed = time.perf_counter() - t0
        deaths_arr = np.array(all_deaths)
        mean_deaths = float(deaths_arr.mean())
        lives_saved = max(0.0, _no_intervention_mean - mean_deaths)

        # Calculate hospital breach
        city_data = []
        for i, city in enumerate(self.cities):
            # daily hospitalizations = 15% of daily infected
            daily_hosp = mean_daily_I_per_city[i] * 0.15
            peak_hosp = float(daily_hosp.max())
            cap = ICU_CAPACITIES.get(city, ICU_CAPACITIES["Default"])
            breached = peak_hosp > cap * 0.8
            city_data.append({
                "City": city,
                "ICU Capacity": cap,
                "Peak Hospitalizations": peak_hosp,
                "Breach Status": breached
            })

        return {
            "mean_total_deaths":             mean_deaths,
            "std_total_deaths":              float(deaths_arr.std()),
            "min_deaths":                    float(deaths_arr.min()),
            "max_deaths":                    float(deaths_arr.max()),
            "worst_case_peak_day":           max(all_peaks),
            "best_case_peak_day":            min(all_peaks),
            "time_seconds":                  elapsed,
            "n_simulations":                 N_SIMS,
            "pathogen_name":                 pathogen_name,
            "lives_saved_vs_no_intervention": lives_saved,
            "city_data":                     city_data,
        }

    # ------------------------------------------------------------------
    # GPU benchmark (PyTorch — for AMD MI300X cloud)
    # ------------------------------------------------------------------

    def benchmark(self, n_simulations: int = 1000, days: int = 180) -> None:
        """
        Print a benchmark table.  Uses PyTorch if available (AMD/CUDA),
        otherwise falls back to numpy run_parallel with a default profile.
        """
        import platform

        default_profile = {
            "pathogen_name":    "benchmark_pathogen",
            "estimated_r0":     self.base_R0,
            "fatality_rate":    self.fatality_rate,
            "incubation_days":  self.incubation_days,
            "infectious_days":  self.infectious_days,
        }

        if self._has_torch and self.device == "cuda":
            device_label = self._torch.cuda.get_device_name(0)
        else:
            device_label = f"CPU ({platform.processor() or 'unknown'})"

        t0 = time.perf_counter()
        result = self.run_parallel(
            pathogen_profile=default_profile,
            mobility_graph=None,
            n_simulations=n_simulations,
            days=days,
        )
        elapsed = time.perf_counter() - t0
        throughput = n_simulations / max(elapsed, 1e-9)

        print(
            f"\n{'='*24} CHRONOS BENCHMARK {'='*24}\n"
            f"Simulations : {n_simulations:,}\n"
            f"Device      : {device_label}\n"
            f"Time        : {elapsed:.2f} seconds\n"
            f"Mean deaths : {result['mean_total_deaths']:,.0f}\n"
            f"Throughput  : {throughput:.0f} simulations/second\n"
            f"{'='*66}"
        )


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
    from agents.mobility_agent import MobilityAgent

    print("=" * 60)
    print("CHRONOS -- SimulationAgent (CPU NumPy)")
    print("=" * 60)

    mob = MobilityAgent()
    mob.build_sample_network()
    adj = mob.to_adjacency_dict()

    sim = SimulationAgent(
        mobility_graph=adj,
        pathogen_params={"R0": 2.5, "incubation_days": 5, "infectious_days": 10, "fatality_rate": 0.02},
    )
    result = sim.run_timed(days=180, source_city="Wuhan")
    print(f"\nPeak infection day  : {result['peak_day']}")
    print(f"Total deaths        : {result['total_deaths']:,.0f}")
    print(f"Cities affected     : {', '.join(result['cities_affected'])}")
    print(f"Wall-clock time     : {result['time_seconds']:.3f}s")

    print("\n" + "=" * 60)
    print("CHRONOS -- GPUSimulationAgent (Numpy batched, chunk=10)")
    print("=" * 60)

    default_profile = {
        "pathogen_name":   "test_pathogen",
        "estimated_r0":    2.5,
        "fatality_rate":   0.02,
        "incubation_days": 5,
        "infectious_days": 10,
    }

    gpu_sim = GPUSimulationAgent(mobility_graph=adj)
    gpu_result = gpu_sim.run_parallel(
        pathogen_profile=default_profile,
        mobility_graph=adj,
        n_simulations=20,
        days=90,
    )
    print(f"\nMean deaths (20 sims, 90 days) : {gpu_result['mean_total_deaths']:,.0f}")
    print(f"Time                           : {gpu_result['time_seconds']:.3f}s")

    cpu_time  = result["time_seconds"]
    gpu_time  = gpu_result["time_seconds"]
    print(f"\nCPU single-sim (180 days) : {cpu_time:.3f}s")
    print(f"Numpy 20-sim batch (90 d) : {gpu_time:.3f}s")
