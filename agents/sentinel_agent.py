import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # type: ignore

"""
SentinelAgent - WHO Disease Outbreak News surveillance agent.

Fetches WHO RSS feed, calls Fireworks AI to extract structured pathogen
information, scores risk, and persists alerts to a local SQLite database.
"""

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import requests
from dotenv import load_dotenv

load_dotenv()

WHO_RSS_URL = "https://www.who.int/feeds/entity/csr/don/en/rss.xml"
FIREWORKS_API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
FIREWORKS_MODEL = "accounts/fireworks/models/llama-v3p1-8b-instruct"
CDC_NWSS_API_URL = "https://data.cdc.gov/resource/2ew6-ywp6.json?$limit=50"

RISK_SCORE_MAP = {"low": 1, "medium": 5, "high": 10}

DB_PATH = Path(__file__).parent.parent / "data" / "cache" / "alerts.db"


class SentinelAgent:
    """
    Pandemic sentinel that monitors WHO Disease Outbreak News, analyses each
    entry with an LLM, and stores structured risk alerts in SQLite.
    """

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        self.api_key: str = os.getenv("FIREWORKS_API_KEY", "")
        self.db_path: Path = DB_PATH
        self._init_db()

    def _init_db(self) -> None:
        """Create the SQLite database and alerts table if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    title           TEXT,
                    link            TEXT,
                    published       TEXT,
                    pathogen_mentions TEXT,
                    risk_score      REAL,
                    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()
        print(f"[SentinelAgent] Database ready at {self.db_path}")

    def _get_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------------
    # Feed fetching
    # ------------------------------------------------------------------

    def fetch_who_feed(self) -> list[dict]:
        """
        Pull the WHO Disease Outbreak News RSS feed.

        Returns
        -------
        list[dict]
            Each element has keys: title, link, published.
        """
        print(f"[SentinelAgent] Fetching WHO feed from {WHO_RSS_URL} ...")
        try:
            feed = feedparser.parse(WHO_RSS_URL)
        except Exception as exc:
            print(f"[SentinelAgent] Feed fetch error: {exc}")
            return []

        entries = []
        for entry in feed.entries:
            entries.append(
                {
                    "title": entry.get("title", ""),
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                }
            )

        print(f"[SentinelAgent] Retrieved {len(entries)} entries from WHO feed.")
        return entries

    def fetch_wastewater_data(self) -> list[dict]:
        """
        Fetch data from the CDC NWSS public API.
        If it fails or times out after 5 seconds, return synthetic data.
        """
        print("[SentinelAgent] Fetching CDC NWSS wastewater data...")
        try:
            resp = requests.get(CDC_NWSS_API_URL, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            results = []
            for item in data:
                # Based on standard CDC NWSS schema, adapt keys if necessary
                site = item.get("key_plot_id", item.get("wwtp_name", "Unknown Site"))
                date = item.get("date_start", item.get("date", "2024-01-01"))
                level = float(item.get("sars_cov_2_copies_l_wastewater", item.get("pcr_target_avg_conc", 0)))
                
                results.append({
                    "site_name": site,
                    "collection_date": date,
                    "concentration_level": level
                })
            
            if results:
                return results
        except Exception as e:
            print(f"[SentinelAgent] Failed to fetch real CDC data: {e}. Falling back to synthetic.")
            
        # Synthetic fallback
        import random
        from datetime import datetime, timedelta
        results = []
        base_date = datetime.now() - timedelta(days=10)
        for i in range(10):
            site = f"Site {random.choice(['Alpha', 'Beta', 'Gamma', 'Delta', 'Echo'])}"
            date = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
            # Generate a realistic-looking curve/noise
            level = max(0, random.normalvariate(500, 200) + (i * 100)) 
            results.append({
                "site_name": site,
                "collection_date": date,
                "concentration_level": level
            })
        return results

    # ------------------------------------------------------------------
    # LLM parsing
    # ------------------------------------------------------------------

    def parse_with_llm(self, title: str, link: str) -> dict:
        """
        Call the Fireworks AI API to extract structured pathogen information
        from a WHO outbreak news title.

        Parameters
        ----------
        title : str
            Article title.
        link : str
            Article URL (included for context).

        Returns
        -------
        dict
            Keys: pathogen, country, risk_level.
        """
        if not self.api_key or self.api_key == "your_key_here":
            print("[SentinelAgent] No valid FIREWORKS_API_KEY -- using mock response.")
            return self._mock_llm_response(title)

        prompt = (
            f"You are a disease surveillance analyst. "
            f"Given this WHO outbreak news title: '{title}', extract: "
            f"1) pathogen name, 2) affected country, 3) risk level (low/medium/high). "
            f"Respond in JSON only with keys: pathogen, country, risk_level."
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": FIREWORKS_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 128,
        }

        try:
            resp = requests.post(
                FIREWORKS_API_URL, headers=headers, json=payload, timeout=30
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            # Strip markdown code fences if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            parsed = json.loads(content)
            return parsed
        except (requests.RequestException, json.JSONDecodeError, KeyError) as exc:
            print(f"[SentinelAgent] LLM parse error for '{title}': {exc}")
            return self._mock_llm_response(title)

    @staticmethod
    def _mock_llm_response(title: str) -> dict:
        """
        Fallback mock response when no valid API key is present.
        Performs simple keyword heuristics so the pipeline still works end-to-end.
        """
        title_lower = title.lower()

        # Simple pathogen detection heuristics
        pathogen = "Unknown"
        for candidate in [
            "Ebola", "Marburg", "Mpox", "Monkeypox", "COVID", "SARS", "MERS",
            "Cholera", "Dengue", "Yellow fever", "Plague", "Anthrax",
            "Influenza", "Measles", "Polio", "Nipah", "Lassa",
        ]:
            if candidate.lower() in title_lower:
                pathogen = candidate
                break

        # Simple risk heuristic
        high_keywords = ["outbreak", "emergency", "death", "fatal", "spread"]
        medium_keywords = ["case", "alert", "report", "cluster"]
        risk_level = "low"
        for kw in high_keywords:
            if kw in title_lower:
                risk_level = "high"
                break
        if risk_level == "low":
            for kw in medium_keywords:
                if kw in title_lower:
                    risk_level = "medium"
                    break

        # Country: take the first word capitalised after 'in' if present
        country = "Unknown"
        words = title.split()
        for idx, word in enumerate(words):
            if word.lower() == "in" and idx + 1 < len(words):
                country = words[idx + 1].strip("–,-–")
                break

        return {"pathogen": pathogen, "country": country, "risk_level": risk_level}

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run_once(self) -> int:
        """
        Fetch the WHO feed, parse the 10 most recent entries with the LLM,
        compute risk scores, and persist results to SQLite.

        Returns
        -------
        int
            Number of alerts saved.
        """
        entries = self.fetch_who_feed()
        recent = entries[:10]

        saved_count = 0
        with self._get_conn() as conn:
            for entry in recent:
                title = entry["title"]
                link = entry["link"]
                published = entry["published"]

                print(f"[SentinelAgent] Analysing: {title[:80]}...")
                parsed = self.parse_with_llm(title, link)

                risk_level = parsed.get("risk_level", "low").lower()
                risk_score = RISK_SCORE_MAP.get(risk_level, 1)
                pathogen_mentions = json.dumps(
                    {
                        "pathogen": parsed.get("pathogen", "Unknown"),
                        "country": parsed.get("country", "Unknown"),
                        "risk_level": risk_level,
                    }
                )

                conn.execute(
                    """
                    INSERT INTO alerts (title, link, published, pathogen_mentions, risk_score, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        title,
                        link,
                        published,
                        pathogen_mentions,
                        risk_score,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                saved_count += 1
                # Polite delay to avoid hammering the API
                time.sleep(0.2)

            conn.commit()

        print(
            f"\n[SentinelAgent] [OK] run_once complete -- {saved_count} alerts saved to {self.db_path}"
        )
        return saved_count

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_high_risk_alerts(self, threshold: float = 5.0) -> list[dict]:
        """
        Return all alerts with risk_score >= threshold.

        Parameters
        ----------
        threshold : float
            Minimum risk score (inclusive). Default 5.0.

        Returns
        -------
        list[dict]
            Each dict mirrors the alerts table schema.
        """
        with self._get_conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM alerts WHERE risk_score >= ? ORDER BY risk_score DESC, created_at DESC",
                (threshold,),
            )
            rows = cursor.fetchall()

        alerts = [dict(row) for row in rows]
        return alerts


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent = SentinelAgent()
    agent.run_once()

    print("\n=== HIGH-RISK ALERTS (score >= 5) ===")
    high_risk = agent.get_high_risk_alerts(threshold=5)
    if not high_risk:
        print("  No high-risk alerts found.")
    else:
        for alert in high_risk:
            mentions = json.loads(alert["pathogen_mentions"])
            print(
                f"  [{alert['risk_score']:>4}] {alert['title'][:60]}... "
                f"| Pathogen: {mentions['pathogen']} | Country: {mentions['country']}"
            )
    print(f"\nTotal high-risk alerts: {len(high_risk)}")
