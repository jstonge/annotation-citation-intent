# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a citation intent annotation and classification project using Dagster for orchestration, Label Studio for human annotation, and ML models for citation intent classification. The project processes the SciRIFF dataset to classify citation intents (Background, Extends, Uses, Motivation, CompareOrContrast, FutureWork).

## Development Setup

### Environment Setup

**Using uv (recommended):**
```bash
uv sync
source .venv/bin/activate  # MacOS/Linux
```

**Using pip:**
```bash
python3 -m venv .venv
source .venv/bin/activate  # MacOS/Linux
pip install -e ".[dev]"
```

### Environment Variables

Required environment variables (stored in `.env`):
- `LABEL_STUDIO_API_KEY`: API key for Label Studio authentication
- `LABEL_STUDIO_URL`: Label Studio server URL (default: https://cclabel.uvm.edu)
- `PROJECT_ID`: Label Studio project ID for dispatching annotations
- `S2_API_KEY`: Semantic Scholar API key (if needed)

### Running Dagster

Start the Dagster UI development server:
```bash
dg dev
```

Then navigate to http://localhost:3000 to access the Dagster UI.

## Architecture

### Core Components

**Dagster Assets Pipeline:**
The project is structured as a Dagster data pipeline with three main asset groups:

1. **ingestion** (`src/annotation_citation_intent/defs/ingestion/`):
   - `load_and_preprocess_datasets`: Loads SciRIFF dataset, filters for citation classification tasks, extracts citation sentences, stores in DuckDB

2. **setup** (`src/annotation_citation_intent/defs/setup/`):
   - `setup_citation_intent_project`: One-time setup to create Label Studio project with citation intent labeling interface

3. **annotate** (`src/annotation_citation_intent/defs/annotate/`):
   - `dispatch_annotations`: Dispatches citations to Label Studio using configurable sampling strategies (random or uncertainty-based active learning)
   - `dispatch_overlap`: Handles overlapping annotations for inter-annotator agreement

**Resources** (`src/annotation_citation_intent/defs/resources.py`):
- `DuckDBResource`: Database connection (stores data in `~/cca.db`)
- `LabelStudioResource`: Manages Label Studio client connection

**Clients** (`src/annotation_citation_intent/clients/`):
- `LabelStudioClient`: Wrapper around Label Studio SDK with methods for project creation, task import/export, and citation-specific workflows

### Data Flow

1. **Ingestion**: SciRIFF dataset → Filter for citation classification → Extract citation sentences → DuckDB tables (`sciriff_train`, `sciriff_val`)
2. **Setup**: Create Label Studio project with citation intent labeling interface (6 classes)
3. **Annotation Dispatch**: Sample citations from DuckDB → Check already dispatched tasks → Apply sampling strategy → Import to Label Studio
4. **Active Learning Loop**: Export labeled data → Train uncertainty model → Sample high-uncertainty examples → Dispatch for annotation

### Sampling Strategies

Located in `dispatch_annotations.py`:
- **Random Sampling**: Uniform random selection of citations
- **Uncertainty Sampling**: Active learning using TF-IDF + Naive Bayes to identify uncertain examples
  - Methods: entropy, least_confidence, margin
  - Requires minimum 10 labeled samples to activate

### Citation Intent Classes

The 6 citation intent categories:
- Background
- Extends
- Uses
- Motivation
- CompareOrContrast
- FutureWork

## Common Workflows

### Running the Full Pipeline

1. Materialize ingestion assets to load data:
   ```
   # In Dagster UI, materialize: load_and_preprocess_datasets
   ```

2. Setup Label Studio project (one-time):
   ```
   # Materialize: setup_citation_intent_project
   # Note the project_id from metadata
   ```

3. Dispatch annotations with config:
   ```python
   # In Dagster UI, configure dispatch_annotations:
   {
     "n_samples": 100,
     "strategy": "random",  # or "uncertainty"
     "project_id": 76,
     "preannotate": false,
     "uncertainty_method": "entropy"  # for uncertainty strategy
   }
   ```

### Working with Label Studio Client

Direct client usage for custom workflows:
```python
from annotation_citation_intent.clients.label_studio_client import LabelStudioClient

client = LabelStudioClient(
    url="https://cclabel.uvm.edu",
    api_key="your-api-key"
)

# Export annotations
annotations = client.export_tasks(project_id=76, export_type="JSON")

# Prepare and import tasks
tasks = client.prepare_citation_tasks(df)
client.import_tasks(project_id=76, tasks=tasks)
```

### ML Training Script

The `context-citation-analysis-01.py` script provides a standalone training pipeline:
- Loads and preprocesses SciRIFF dataset
- Trains RoBERTa-large for citation intent classification
- Integrates with Weights & Biases for experiment tracking
- Uses GPU 7 by default (configurable via `CUDA_VISIBLE_DEVICES`)

## Data Storage

- **DuckDB Database**: `~/cca.db` contains:
  - `sciriff_train`: Filtered training citations
  - `sciriff_val`: Filtered validation citations
- **Label Studio**: Stores annotation tasks and human labels
- **Model Cache**: `./model_cache/` for transformer models
- **Results**: `./results/` and `./output/` for training artifacts

## Key Implementation Details

### Citation Text Extraction

The ingestion pipeline handles multiple SciRIFF input formats:
- "Context with Citation:" format (with `<cite>` tags)
- "Citation Sentence:" format
- Cleans extra spaces around punctuation

### Deduplication

`dispatch_annotations` automatically:
- Exports existing tasks from Label Studio
- Extracts already-dispatched citations
- Filters them out before sampling to avoid duplicates

### Active Learning

Uncertainty sampling requires:
- At least 10 labeled samples from Label Studio
- Falls back to random sampling if insufficient labels
- Uses sklearn models (TF-IDF vectorizer + Multinomial Naive Bayes) for quick uncertainty estimation
