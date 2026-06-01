import os
import argparse
import requests
import json
import re
import pandas as pd
from typing import Tuple, Optional


class CrimeDataRAG:
    """
    Lightweight RAG (Retrieval-Augmented Generation) pipeline for crime data.
    Retrieves relevant facts from data, then generates a natural-language answer using an LLM.
    RAG sharply reduces hallucinations vs. pure generation because the LLM is grounded in context.
    """

    def __init__(self, csv_path: str, model_name: str, ollama_url: str = "http://localhost:11434/api/generate", top_k: int = 6) -> None:
        """
        Initializes the CrimeDataRAG pipeline, loading and pre-aggregating the data.

        Converts the wide table into a long table ("tidy data") where each row is (Borough, Major, Minor, Period, Count).
        WHY:
        - Analytical tasks are simpler on tidy/long data
        - Yearly questions are common; extracting Year makes yearly summaries trivial and fast.
        - Converting Count to integers avoids mixed types and enables numeric aggregations.
        """
        self.csv_path = csv_path
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.top_k = top_k

        # 1. Load and pre-aggregate data
        df = pd.read_csv(self.csv_path, low_memory=False)

        # Identify period columns like '202411', '202503'
        period_cols = [c for c in df.columns if c.isdigit() and len(c) == 6]
        id_vars = ["BoroughName", "MajorText", "MinorText"]
        for c in id_vars:
            if c not in df.columns:
                raise ValueError(f"Expected column '{c}' not found in CSV.")

        long_df = df.melt(id_vars=id_vars, value_vars=period_cols,
                          var_name="Period", value_name="Count")
        long_df["Count"] = pd.to_numeric(long_df["Count"], errors="coerce").fillna(0).astype(int)
        long_df["Year"] = long_df["Period"].str[:4].astype(int)

        # Computes per-borough, per-year, per-major-category totals.
        # Also computes per-borough, per-year overall totals.
        # Merges totals so each row carries both the category count and the annual total.
        # WHY:
        # - Pre-aggregation trades a little memory/computation upfront for O(1)-ish lookups during Q&A
        # - This mirrors a basic OLAP idea: precompute common aggregates to answer queries instantly.

        # Yearly by borough & major
        yearly = (
            long_df.groupby(["BoroughName", "Year", "MajorText"], as_index=False)["Count"].sum()
        )

        # Borough-year totals (all categories)
        yearly_totals = (
            long_df.groupby(["BoroughName", "Year"], as_index=False)["Count"].sum()
            .rename(columns={"Count": "TotalCount"})
        )

        # Merge totals
        self.yearly = yearly.merge(yearly_totals, on=["BoroughName", "Year"], how="left")

        # Collects valid borough names and years from the data.
        # WHY:
        # - Keeps parsing and validation cheap.
        # - Ensures answers only reference what's present in the dataset (Data-grounded UX).

        # Helpers to speed lookups
        self.ALL_BOROUGHS = sorted(self.yearly["BoroughName"].unique())
        self.BOROUGH_SET = {b.lower(): b for b in self.ALL_BOROUGHS}  # lower->proper case
        self.ALL_YEARS = sorted(self.yearly["Year"].unique())

        # === 2) Parse the user's question ===
        self.YEAR_RE = re.compile(r"\b(20\d{2})\b")

    def parse_question(self, q: str) -> Tuple[Optional[str], Optional[int]]:
        """
        Looks for a borough by substring match.
        Extracts a year with a regex like 2019.

        WHY:
        - This is the simplest reliable entity extraction for a constrained domain (fixed list of boroughs, years).
        - Avoids heavy NLP while being robust for well-formed questions.
        - Keeps latency low and dependencies minimal.
        """
        ql = q.lower()

        # Find borough by exact substring match
        found_borough = None
        for b in self.ALL_BOROUGHS:
            if b.lower() in ql:
                found_borough = b
                break

        # Find a year (e.g., 2019)
        m = self.YEAR_RE.search(q)
        found_year = int(m.group(1)) if m else None

        return found_borough, found_year

    def make_context(self, borough: str, year: int) -> str:
        """
        Filters to the requested borough/year.
        Summarizes the annual total and top N major categories.
        Returns a tight text block for the LLM.

        WHY:
        - In RAG, the trick is to provide only the most relevant facts - short enough to fit the model's context window, rich enough to answer the question.
        - Listing top categories plus totals answers common queries directly and keeps the model grounded.
        - Limiting to `top_k` reduces noise and prompt length -> better accuracy and lower latency.
        """
        # Filter to borough-year
        by = self.yearly[(self.yearly["BoroughName"] == borough) & (self.yearly["Year"] == year)]
        if by.empty:
            return ""

        total = int(by["TotalCount"].iloc[0])
        top = by.sort_values("Count", ascending=False).head(self.top_k)

        lines = [f"Borough: {borough}", f"Year: {year} — Total recorded offences: {total}"]
        for _, row in top.iterrows():
            lines.append(f"- {row['MajorText']}: {int(row['Count'])}")

        return "\n".join(lines)

    def generate_answer(self, question: str, context: str) -> str:
        """
        If context is empty (unknown borough/year), returns a friendly hint.
        Otherwise constructs a grounding prompt: "Use only this context, if it's not there, say so."
        Calls the local model via the Ollama HTTP API.

        WHY:
        - The "use only this context" instruction is a standard anti-hallucination guardrail.
        - Clear failure handling improves reliability and debuggability.
        """
        if not context:
            return ("I couldn't find enough information for that borough/year. "
                    "Try specifying a London borough and a year that exists in the data.")

        prompt = (
            "You are a precise data assistant. Using only the following context, "
            "answer the question about London borough crime. If the answer is not "
            "explicit in the context, say you don't have enough information.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )

        data = {"model": self.model_name, "prompt": prompt, "stream": False}
        resp = requests.post(self.ollama_url, json=data, timeout=120)
        if resp.status_code == 200:
            try:
                return json.loads(resp.text).get("response", "Error: Could not parse response.")
            except json.JSONDecodeError:
                return resp.text
        return f"Error: API call failed with status {resp.status_code}"

    def run(self) -> None:
        """
        Simple REPL UI.
        If the user omits a year, it defaults to the latest year in the data.
        If they omit a borough, it nudges them.

        WHY:
        - Good human-in-the-loop design: guide the user to give high-signal queries rather than guessing and risking wrong retrieval.
        - Defaulting to the latest year is a common temporal fallback that users typically expect.
        """
        print("London Borough Crime Q&A (in-memory) — type 'quit' to exit")
        print("Try: Top crimes in Camden in 2019?")
        while True:
            q = input("\nQuestion: ").strip()
            if q.lower() in {"quit", "exit"}:
                break

            borough, year = self.parse_question(q)

            # Friendly hints if missing
            if not borough:
                print("Tip: Please include a London borough (e.g., 'Camden', 'Croydon').")
            if not year:
                # fallback to latest available year if user omitted one
                year = max(self.ALL_YEARS)

            ctx = self.make_context(borough, year) if borough and year else ""
            answer = self.generate_answer(q, ctx)
            print("\nAnswer:\n" + answer)


def load_config(config_path: str = "config.json") -> dict:
    """Loads configuration from a JSON file."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

if __name__ == "__main__":
    config = load_config()

    parser = argparse.ArgumentParser(description="Run the Crime Data RAG pipeline.")
    parser.add_argument("--csv_path", type=str, default=config.get("csv_path"), help="Path to the crime CSV.")
    parser.add_argument("--model", type=str, default=config.get("model_name", "gemma3:4b-it-qat"), help="Ollama model name.")
    parser.add_argument("--ollama_url", type=str, default=config.get("ollama_url", "http://localhost:11434/api/generate"), help="Ollama API URL.")
    parser.add_argument("--top_k", type=int, default=config.get("top_k", 6), help="Number of top crime categories to include in context.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to configuration JSON file.")

    args = parser.parse_args()

    # Allow custom config file to override defaults if explicitly provided
    if args.config != "config.json":
        custom_config = load_config(args.config)
        # Update empty args with custom config
        if not getattr(args, "csv_path") and "csv_path" in custom_config:
             args.csv_path = custom_config["csv_path"]

    if not args.csv_path:
        parser.error("csv_path must be provided via command line or config file.")

    rag = CrimeDataRAG(
        csv_path=args.csv_path,
        model_name=args.model,
        ollama_url=args.ollama_url,
        top_k=args.top_k
    )
    rag.run()
