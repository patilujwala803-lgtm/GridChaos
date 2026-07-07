"""
MobilityAgent — Global air-travel network modelling for pandemic spread.

Builds a weighted directed graph of 20 major cities using NetworkX, with
edge weights representing approximate daily passenger flows between cities.
"""

from __future__ import annotations

import networkx as nx


class MobilityAgent:
    """
    Represents the global air-travel mobility network as a NetworkX DiGraph.

    Nodes  : major world cities relevant to pandemic spread.
    Edges  : directed connections with 'weight' = approximate daily passengers.
    """

    # 20 major cities ordered geographically
    CITIES: list[str] = [
        "Wuhan", "Beijing", "Shanghai", "Hong Kong", "Singapore",
        "Tokyo", "Seoul", "Bangkok", "Mumbai", "Delhi",
        "Dubai", "London", "Paris", "Frankfurt", "New York",
        "Los Angeles", "Chicago", "Sydney", "Johannesburg", "Nairobi",
    ]

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()

    # ------------------------------------------------------------------
    # Network construction
    # ------------------------------------------------------------------

    def build_sample_network(self) -> nx.DiGraph:
        """
        Construct a weighted directed graph of 20 major pandemic-relevant cities.

        Edge weights represent approximate daily commercial-flight passengers
        in each direction (sourced from IATA/OAG public summaries, rounded to
        nearest hundred for clarity).

        Returns
        -------
        nx.DiGraph
            The completed mobility graph stored as self.graph.
        """
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.CITIES)

        # ------------------------------------------------------------------ #
        # Edge list: (source, target, daily_passengers)                       #
        # Edges are added bidirectionally unless asymmetry is meaningful.     #
        # ------------------------------------------------------------------ #
        edges: list[tuple[str, str, int]] = [
            # --- China internal & regional ---
            ("Wuhan",        "Beijing",     4_500),
            ("Beijing",      "Wuhan",       4_200),
            ("Wuhan",        "Shanghai",    3_800),
            ("Shanghai",     "Wuhan",       3_600),
            ("Beijing",      "Shanghai",    9_000),
            ("Shanghai",     "Beijing",     8_800),
            ("Beijing",      "Hong Kong",   5_200),
            ("Hong Kong",    "Beijing",     5_000),
            ("Shanghai",     "Hong Kong",   6_500),
            ("Hong Kong",    "Shanghai",    6_300),
            # --- Greater Asia ---
            ("Hong Kong",    "Singapore",   7_000),
            ("Singapore",    "Hong Kong",   7_200),
            ("Hong Kong",    "Tokyo",       5_500),
            ("Tokyo",        "Hong Kong",   5_300),
            ("Hong Kong",    "Bangkok",     5_800),
            ("Bangkok",      "Hong Kong",   5_600),
            ("Singapore",    "Bangkok",     6_200),
            ("Bangkok",      "Singapore",   6_000),
            ("Singapore",    "Tokyo",       4_800),
            ("Tokyo",        "Singapore",   4_600),
            ("Tokyo",        "Seoul",       8_500),
            ("Seoul",        "Tokyo",       8_300),
            ("Beijing",      "Tokyo",       4_200),
            ("Tokyo",        "Beijing",     4_000),
            ("Singapore",    "Mumbai",      3_500),
            ("Mumbai",       "Singapore",   3_300),
            ("Dubai",        "Mumbai",      9_500),
            ("Mumbai",       "Dubai",       9_200),
            ("Dubai",        "Delhi",       8_800),
            ("Delhi",        "Dubai",       8_500),
            ("Singapore",    "Delhi",       3_200),
            ("Delhi",        "Singapore",   3_000),
            ("Bangkok",      "Mumbai",      2_800),
            ("Mumbai",       "Bangkok",     2_600),
            # --- Middle East to Europe ---
            ("Dubai",        "London",      6_500),
            ("London",       "Dubai",       6_300),
            ("Dubai",        "Frankfurt",   4_200),
            ("Frankfurt",    "Dubai",       4_000),
            ("Dubai",        "Paris",       3_800),
            ("Paris",        "Dubai",       3_600),
            # --- Europe internal ---
            ("London",       "Paris",       7_200),
            ("Paris",        "London",      7_000),
            ("London",       "Frankfurt",   6_000),
            ("Frankfurt",    "London",      5_800),
            ("Paris",        "Frankfurt",   5_500),
            ("Frankfurt",    "Paris",       5_300),
            # --- Asia to Europe ---
            ("Hong Kong",    "London",      3_000),
            ("London",       "Hong Kong",   2_800),
            ("Singapore",    "London",      3_400),
            ("London",       "Singapore",   3_200),
            ("Tokyo",        "London",      2_500),
            ("London",       "Tokyo",       2_300),
            ("Beijing",      "Frankfurt",   2_800),
            ("Frankfurt",    "Beijing",     2_600),
            # --- Trans-Atlantic ---
            ("New York",     "London",      8_000),
            ("London",       "New York",    7_800),
            ("New York",     "Paris",       5_500),
            ("Paris",        "New York",    5_300),
            ("New York",     "Frankfurt",   5_000),
            ("Frankfurt",    "New York",    4_800),
            # --- North America internal ---
            ("New York",     "Los Angeles", 12_000),
            ("Los Angeles",  "New York",    11_800),
            ("New York",     "Chicago",     9_500),
            ("Chicago",      "New York",    9_300),
            ("Chicago",      "Los Angeles", 8_200),
            ("Los Angeles",  "Chicago",     8_000),
            # --- Americas to Asia-Pacific ---
            ("Los Angeles",  "Tokyo",       4_500),
            ("Tokyo",        "Los Angeles", 4_300),
            ("Los Angeles",  "Seoul",       4_000),
            ("Seoul",        "Los Angeles", 3_800),
            ("Los Angeles",  "Sydney",      3_500),
            ("Sydney",       "Los Angeles", 3_300),
            ("Los Angeles",  "Singapore",   2_800),
            ("Singapore",    "Los Angeles", 2_600),
            # --- Oceania & Africa ---
            ("Sydney",       "Singapore",   4_000),
            ("Singapore",    "Sydney",      3_800),
            ("Sydney",       "Hong Kong",   3_200),
            ("Hong Kong",    "Sydney",      3_000),
            ("Sydney",       "Tokyo",       2_800),
            ("Tokyo",        "Sydney",      2_600),
            ("Johannesburg", "Dubai",       3_600),
            ("Dubai",        "Johannesburg",3_400),
            ("Johannesburg", "London",      3_000),
            ("London",       "Johannesburg",2_800),
            ("Johannesburg", "Nairobi",     1_800),
            ("Nairobi",      "Johannesburg",1_700),
            ("Nairobi",      "Dubai",       2_200),
            ("Dubai",        "Nairobi",     2_100),
            ("Nairobi",      "London",      1_600),
            ("London",       "Nairobi",     1_500),
            ("Johannesburg", "Singapore",   1_800),
            ("Singapore",    "Johannesburg",1_700),
        ]

        for src, dst, passengers in edges:
            self.graph.add_edge(src, dst, weight=passengers)

        print(
            f"[MobilityAgent] Network built — "
            f"{self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges."
        )
        return self.graph

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_neighbors(self, city: str) -> list[dict]:
        """
        Return direct outbound connections from *city* with their weights.

        Parameters
        ----------
        city : str
            Source city name.

        Returns
        -------
        list[dict]
            Each dict has keys: city (str), weight (int).

        Raises
        ------
        KeyError
            If the city is not present in the graph.
        """
        if city not in self.graph:
            raise KeyError(f"City '{city}' not found in mobility graph.")
        neighbors = []
        for neighbor, data in self.graph[city].items():
            neighbors.append({"city": neighbor, "weight": data.get("weight", 0)})
        neighbors.sort(key=lambda x: x["weight"], reverse=True)
        return neighbors

    def get_spread_path(self, source: str, target: str) -> list[str]:
        """
        Find the fastest pandemic spread route between two cities.

        Uses Dijkstra shortest path on *inverse* edge weights so that
        high-traffic routes (more passengers → faster spread) are preferred.

        Parameters
        ----------
        source : str
            Origin city.
        target : str
            Destination city.

        Returns
        -------
        list[str]
            Ordered list of city names from source to target.

        Raises
        ------
        nx.NetworkXNoPath
            If no path exists between the two cities.
        """
        # Invert weights so high-passenger edges have lower "cost" (spread faster)
        def weight_fn(u, v, data):
            w = data.get("weight", 1)
            return 1_000_000 / max(w, 1)

        try:
            path = nx.shortest_path(
                self.graph, source=source, target=target, weight=weight_fn
            )
        except nx.NetworkXNoPath:
            raise nx.NetworkXNoPath(
                f"No path found from '{source}' to '{target}'."
            )
        return path

    def to_adjacency_dict(self) -> dict[str, dict[str, int]]:
        """
        Serialise the graph as a plain Python dictionary.

        Returns
        -------
        dict[str, dict[str, int]]
            ``{city: {neighbor: weight, …}, …}``
        """
        adj: dict[str, dict[str, int]] = {}
        for city in self.graph.nodes:
            adj[city] = {}
            for neighbor, data in self.graph[city].items():
                adj[city][neighbor] = data.get("weight", 0)
        return adj


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent = MobilityAgent()
    agent.build_sample_network()

    print(f"\nNodes : {agent.graph.number_of_nodes()}")
    print(f"Edges : {agent.graph.number_of_edges()}")

    print("\nSpread path from Wuhan → New York:")
    path = agent.get_spread_path("Wuhan", "New York")
    print("  →  ".join(path))

    print("\nTop outbound connections from Hong Kong:")
    for n in agent.get_neighbors("Hong Kong")[:5]:
        print(f"  {n['city']:<20} {n['weight']:>6} passengers/day")
