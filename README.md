# Crime Data RAG Pipeline

A lightweight Retrieval-Augmented Generation (RAG) pipeline for questioning London borough crime data. This project fetches relevant facts from a local dataset and generates natural-language answers using a large language model (LLM) powered by Ollama.

## Why Deterministic Pandas Retrieval?

Relying on standard vector embeddings for tabular data often leads to "tabular hallucinations" where the LLM might average out numbers, miss exact matches, or fail to understand table structures.

To prevent this, this project uses **deterministic retrieval via Pandas**.
- The script pre-aggregates data using a basic OLAP approach (fast, O(1)-ish lookups).
- Entities (like the borough and year) are extracted from the question deterministically using substring matching and regular expressions.
- The pipeline builds a tightly scoped, exact factual context string that forces the LLM to only respond based on hard facts.

By combining the robustness of deterministic data processing with the natural language capabilities of an LLM, we ensure highly accurate and grounded answers.

## Requirements

The core script requires Python 3 and a few dependencies.
Install them via the `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Ollama Setup

You also need [Ollama](https://ollama.com/) running locally to serve the LLM.
1. Install Ollama from their official website.
2. Pull the desired model (default is `gemma3:4b-it-qat`):

```bash
ollama run gemma3:4b-it-qat
```

## Configuration

This project includes a `config.json` file for easy setup. By default, it looks like this:

```json
{
  "csv_path": "MPS_Borough_Level_Crime.csv",
  "model_name": "gemma3:4b-it-qat",
  "ollama_url": "http://localhost:11434/api/generate",
  "top_k": 6
}
```

## Usage

You can run the script directly from the command line. If `config.json` is configured correctly, no arguments are needed.

```bash
python crime_bot.py
```

### Optional Arguments
You can override any configuration defaults using command-line arguments:
- `--csv_path`: Path to your CSV file containing the crime data.
- `--model`: Specify a different Ollama model name (default: `gemma3:4b-it-qat`).
- `--ollama_url`: The URL for your Ollama API instance.
- `--top_k`: The number of top crime categories to include in the context.
- `--config`: Provide an alternative configuration file path.

### Interactive CLI

Once running, you will be prompted to ask questions:

```text
London Borough Crime Q&A (in-memory) — type 'quit' to exit
Try: Top crimes in Camden in 2019?

Question: What were the most common crimes in Croydon in 2021?

Answer:
In 2021, the most common recorded offenses in Croydon were:
- Violence Against the Person: 11045
- Theft: 6012
- Vehicle Offences: 4101
...
```

![CLI Screenshot Placeholder](placeholder_screenshot.png)
