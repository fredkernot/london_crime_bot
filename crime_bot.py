import requests # used for HTTP requests
import json
import re # regular expression module - to search for patterns and strings
import pandas as pd # Pandas is a software library written for Python for data manipulation and analysis.


# Settings
CSV_PATH = "MPS_Borough_Level_Crime.csv"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b-it-qat"

"""
We are building a lightweight RAG (Retrieval_Augmented Generation) pipeline:
    - Retrieve relevant facts from data,
    - then generate a natural-language answer using an LLM.
RAG sharply reduces hallucinations vs. pure generation because the LLM is grounded in context.
"""

# 1. Load and pre-aggregate data
df = pd.read_csv(CSV_PATH, low_memory = False)

"""
Converts the wide table into a long table ("tidy data") where each row is (Borough, Major, Minor, Period, Count).
WHY:
- Analytical tasks are simpler on tidy/long data
- Yearly questions are common; extracting Year makes yearly summaries trivial and fast.
- Converting Count to integers avoids mixed types and enables numeric aggregations.
"""

# Identify period columns like '202411', '202503'
period_cols = [c for c in df.columns if c.isdigit() and len(c) == 6]
id_vars = ["BoroughName", "MajorText", "MinorText"]
for c in id_vars:
    if c not in df.columns:
        raise ValueError(f"Expected column '{c}' not found in CSV.")
    
long_df = df.melt(id_vars = id_vars, value_vars = period_cols,
                  var_name = "Period", value_name = "Count")
long_df["Count"] = pd.to_numeric(long_df["Count"], errors = "coerce").fillna(0).astype(int)
long_df["Year"] = long_df["Period"].str[:4].astype(int)

"""
Computes per-bourough, per-year, per-major-category totals.
Also computes per-borough, per-year overall totals.
Merges totals so each row carries both the category count and the annual total.
WHY:
- Pre-aggregation trades a little memory/computation upfront for O(1)-ish lookups during Q&A
- This mirrors a basic OLAP idea: precompute common aggreagates to answer queries instantly.
"""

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
yearly = yearly.merge(yearly_totals, on=["BoroughName", "Year"], how="left")

"""
Collects valid borough names and years from the data.
WHY:
- Keeps parsing and validation cheap.
Ensures answers only reference wha's present in the dataset 9Data-grounded UX).
"""

# Helpers to speed lookups
ALL_BOROUGHS = sorted(yearly["BoroughName"].unique())
BOROUGH_SET = {b.lower(): b for b in ALL_BOROUGHS}  # lower->proper case
ALL_YEARS = sorted(yearly["Year"].unique())

"""
Looks for a borough by substring match.
Extracts a year with a regex like 2019
WHY:
- This is the simplest reliable entity extraction for a constrained domain (fixed list of boroughs, years).
Avoids heavy NLP while being robust for well-formed questions.
Keeps latency low and dependencies minimal.
"""

# === 2) Parse the user's question ===
YEAR_RE = re.compile(r"\b(20\d{2})\b")

def parse_question(q: str):
    ql = q.lower()

    # Find borough by exact substring match
    found_borough = None
    for b in ALL_BOROUGHS:
        if b.lower() in ql:
            found_borough = b
            break

    # Find a year (e.g., 2019)
    m = YEAR_RE.search(q)
    found_year = int(m.group(1)) if m else None

    return found_borough, found_year

"""
Filters to the requested borough/year.
Summarises the annual total and top N major categories.
Returns a tight text block for the LLM
WHY:
- In RAG, the trick is to provide only the most relevant facts - short enough to fit the model's context window, rich enough to answer the question.
- Listing top categories plus toatls answers common queries directly and keeps the model grounded.
Limiting to `top_k` reduces noise and prompt length -> better accuracy and lower latency.
"""

# === 3) Build a minimal context string (in memory) ===
def make_context(borough: str, year: int, top_k: int = 6) -> str:
    # Filter to borough-year
    by = yearly[(yearly["BoroughName"] == borough) & (yearly["Year"] == year)]
    if by.empty:
        return ""

    total = int(by["TotalCount"].iloc[0])
    top = by.sort_values("Count", ascending=False).head(top_k)

    lines = [f"Borough: {borough}", f"Year: {year} — Total recorded offences: {total}"]
    for _, row in top.iterrows():
        lines.append(f"- {row['MajorText']}: {int(row['Count'])}")

    return "\n".join(lines)

"""
If context is empty (unknown borough/year), returns a friendly hint.
Otherwise constructs a grounding prompt: "Use only this context, if it's not there, say so."
Calls the local model via the Ollama HTTP API.
WHY:
- The "use only this context" instruction is a standard anti-hallucination guardrail.
- Clear failure handling improves reliability and debuggability.
"""

# === 4) Generate answer with Ollama ===
def generate_answer(question, context):
    if not context:
        return ("I couldn't find enough information for that borough/year. "
                "Try specifying a London borough and a year that exists in the data.")

    prompt = (
        "You are a precise data assistant. Using only the following context, "
        "answer the question about London borough crime. If the answer is not "
        "explicit in the context, say you don't have enough information.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    data = {"model": MODEL_NAME, "prompt": prompt, "stream": False}
    resp = requests.post(OLLAMA_URL, json=data, timeout=120)
    if resp.status_code == 200:
        try:
            return json.loads(resp.text).get("response", "Error: Could not parse response.")
        except json.JSONDecodeError:
            return resp.text
    return f"Error: API call failed with status {resp.status_code}"

"""
Simple REPL UI.
If the user imits a year, it defaults to the latest year in the data.
If they omit a borough, it nudges them.
WHY:
- Good human-in-the-loop design: guide the user to give high-signal queries rather than guessing and risking wrong retrieval.
- Defaulting to the latest year is a common temporal fallback that users typically expect.
"""

# === 5) Main loop ===
if __name__ == "__main__":
    print("London Borough Crime Q&A (in-memory) — type 'quit' to exit")
    print("Try: Top crimes in Camden in 2019?")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in {"quit", "exit"}:
            break

        borough, year = parse_question(q)

        # Friendly hints if missing
        if not borough:
            print("Tip: Please include a London borough (e.g., 'Camden', 'Croydon').")
        if not year:
            # fallback to latest available year if user omitted one
            year = max(ALL_YEARS)

        ctx = make_context(borough, year) if borough and year else ""
        answer = generate_answer(q, ctx)
        print("\nAnswer:\n" + answer)