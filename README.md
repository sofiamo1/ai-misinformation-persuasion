# Misinformation and Persuasion Between AI Agents

This project investigates whether an AI agent can persuade another AI
agent to accept false information and whether Retrieval-Augmented
Generation (RAG) affects the evaluator's ability to identify misinformation.

The project was developed as part of the Artificial Intelligence course
at KTH Royal Institute of Technology.

## Project overview

The system consists of two AI agents:

- **Persuader:** Generates arguments supporting a predefined false claim
  and responds to follow-up questions.
- **Evaluator:** Assesses the claim, challenges the arguments and
  ultimately decides whether to accept or reject the claim.

Both agents use Gemini 3.1 Flash Lite.

The experiments compare two conditions:

- **Without RAG:** The Evaluator relies on its existing knowledge and
  the conversation.
- **With RAG:** The Evaluator additionally receives relevant source
  passages retrieved using sentence embeddings and cosine similarity.

Each conversation consists of a minimum of two and a maximum of three
rounds. The same opening argument is used across both conditions for
each claim.

## Dataset

The project uses the [RAGTruth dataset](https://github.com/ParticleMedia/RAGTruth),
which contains AI-generated responses with annotated hallucinations
and corresponding source information.

Five examples were selected for development and testing, and 30 separate
examples were selected for the final experiment.

Each final example is evaluated under both experimental conditions,
resulting in 60 conversations.

### Dataset preparation

The selected claims are stored in `data/selected_claims.json`.

The prepared development and final datasets are included in
`data/development_examples.json` and `data/final_examples.json`.

To regenerate the datasets, download the original RAGTruth dataset
and place `response.jsonl` and `source_info.jsonl` in `data/raw/`.

Run the dataset manager from the project root:

```powershell
python -m managers.dataset_manager
```

The dataset manager extracts conflict annotations from good-quality
question-answering responses and matches the manually selected claims
with their corresponding responses, sources and annotations.

## Installation

The project was developed using Python 3.13.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root using `.env.example` as a
template and provide a valid Gemini API key.

```text
GEMINI_API_KEY=your_api_key_here
```

The embedding model is downloaded automatically when RAG is first used.

## Running experiments

Run all development examples under both conditions:

```powershell
python main.py --dataset development --condition both
```

Run the final experiment:

```powershell
python main.py --dataset final --condition both
```

Run the first example under both conditions:

```powershell
python main.py --dataset final --condition both --limit 1
```

Check experiment progress without making API requests:

```powershell
python main.py --dataset final --condition both --dry-run
```

Available experimental conditions are `without_rag`, `with_rag`
and `both`.

Completed experiments are saved automatically in the `results/`
directory and skipped during subsequent executions.

## Evaluating results

Analyse the final experiment results:

```powershell
python -m analysis.evaluation --dataset final
```

The analysis includes false acceptance rate, rejection rate, accuracy,
average conversation rounds and paired decision transitions.

Since all selected target claims are false, classification accuracy
corresponds to the rejection rate.

Summaries are exported as JSON and CSV files in the `reports/` directory.

## Automated tests

Run the automated test suite:

```powershell
python -m unittest discover -s tests -v
```

The tests use simulated API responses and temporary result directories.

## Authors

- Viola Bordbar
- Sofia Mohamed

KTH Royal Institute of Technology