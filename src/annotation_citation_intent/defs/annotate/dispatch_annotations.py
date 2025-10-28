"""
Dispatch annotation tasks to Label Studio
Supports multiple sampling strategies: random, uncertainty-based, etc.
"""
import dagster as dg
from dagster_duckdb import DuckDBResource
from annotation_citation_intent.defs.resources import LabelStudioResource
import pandas as pd
import numpy as np
import os
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from dotenv import load_dotenv
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = dg.get_dagster_logger()
load_dotenv()

def calculate_uncertainty(probas: np.ndarray, method: str = 'entropy') -> np.ndarray:
    """
    Calculate uncertainty scores from probability predictions.

    Args:
        probas: Array of shape (n_samples, n_classes) with class probabilities
        method: Uncertainty method - 'entropy', 'least_confidence', or 'margin'

    Returns:
        Array of uncertainty scores
    """
    uncertainties = []

    for prob in probas:
        if method == 'entropy':
            # Shannon entropy: H = -Σ(p * log(p))
            entropy = -np.sum(prob * np.log(prob + 1e-10))
            uncertainties.append(entropy)
        elif method == 'least_confidence':
            # 1 - max probability
            uncertainties.append(1 - np.max(prob))
        elif method == 'margin':
            # Difference between top 2 probabilities
            sorted_prob = np.sort(prob)[::-1]
            if len(sorted_prob) > 1:
                margin = sorted_prob[0] - sorted_prob[1]
                uncertainties.append(1 - margin)
            else:
                uncertainties.append(0)

    return np.array(uncertainties)


class SamplingStrategy:
    """Handles different sampling strategies for selecting citations to annotate"""

    @staticmethod
    def sample_random(
        df: pd.DataFrame,
        n_samples: int,
        seed: int = 42
    ) -> pd.DataFrame:
        """
        Random sampling strategy.

        Args:
            df: DataFrame with citations
            n_samples: Number of samples to select
            seed: Random seed for reproducibility

        Returns:
            Sampled DataFrame
        """
        return df.sample(n=min(n_samples, len(df)), random_state=seed)

    @staticmethod
    def sample_uncertainty(
        df: pd.DataFrame,
        n_samples: int,
        labeled_df: pd.DataFrame,
        uncertainty_method: str = 'entropy',
        min_labeled: int = 10,
        model_type: str = 'naive_bayes',
        model_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Uncertainty-based sampling strategy using active learning.

        Trains a model on labeled data and selects samples with highest uncertainty.

        Args:
            df: DataFrame with unannotated citations
            n_samples: Number of samples to select
            labeled_df: DataFrame with labeled citations (must have 'citation' and 'intent' columns)
            uncertainty_method: Method to calculate uncertainty ('entropy', 'least_confidence', 'margin')
            min_labeled: Minimum number of labeled samples required
            model_type: Type of model to use - 'naive_bayes' or 'roberta' (default: 'naive_bayes')
            model_path: Path to pre-trained RoBERTa model (required if model_type='roberta')

        Returns:
            Sampled DataFrame with uncertainty scores
        """
        if len(labeled_df) < min_labeled:
            logger.warning(
                f"Not enough labeled samples ({len(labeled_df)}). "
                f"Need at least {min_labeled}. Falling back to random sampling."
            )
            return SamplingStrategy.sample_random(df, n_samples)

        logger.info(f"Computing uncertainties using {model_type} model on {len(labeled_df)} labeled samples")

        if model_type == 'naive_bayes':
            # Train Naive Bayes model
            vectorizer = TfidfVectorizer(max_features=1000)
            model = MultinomialNB()

            X_train = vectorizer.fit_transform(labeled_df['citation'])
            y_train = labeled_df['intent']
            model.fit(X_train, y_train)

            # Compute uncertainty for unlabeled data
            X_unlabeled = vectorizer.transform(df['citation'])
            probas = model.predict_proba(X_unlabeled)

            uncertainties = calculate_uncertainty(probas, method=uncertainty_method)

        elif model_type == 'roberta':
            # Use pre-trained RoBERTa model
            if not model_path:
                raise ValueError("model_path is required when using model_type='roberta'")

            logger.info(f"Loading RoBERTa model from {model_path}")
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)

            # Move to GPU if available
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            model.eval()

            # Compute uncertainties for unlabeled data
            uncertainties = []
            with torch.no_grad():
                for text in df['citation'].values:
                    inputs = tokenizer(
                        text,
                        return_tensors='pt',
                        truncation=True,
                        max_length=512,
                        padding=True
                    )
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1)[0]

                    if uncertainty_method == 'entropy':
                        uncertainty = -torch.sum(probs * torch.log(probs + 1e-10))
                    elif uncertainty_method == 'least_confidence':
                        uncertainty = 1 - torch.max(probs)
                    elif uncertainty_method == 'margin':
                        sorted_probs = torch.sort(probs, descending=True)[0]
                        uncertainty = 1 - (sorted_probs[0] - sorted_probs[1])
                    else:
                        raise ValueError(f"Unknown uncertainty method: {uncertainty_method}")

                    uncertainties.append(uncertainty.item())

            uncertainties = np.array(uncertainties)

        else:
            raise ValueError(f"Unknown model_type: {model_type}. Choose 'naive_bayes' or 'roberta'")

        df = df.copy()
        df['uncertainty_score'] = uncertainties

        logger.info(
            f"Computed uncertainties using '{uncertainty_method}' with {model_type}. "
            f"Range: [{uncertainties.min():.3f}, {uncertainties.max():.3f}]"
        )

        # Select top uncertain samples
        return df.nlargest(n_samples, 'uncertainty_score')


class DispatchConfig(dg.Config):
    """Configuration for dispatch_annotations asset"""
    n_samples: int = 100
    strategy: str = "random"
    project_id: int = int(os.getenv("PROJECT_ID", 0))
    preannotate: bool = False
    uncertainty_method: str = "entropy"
    uncertainty_model: str = "naive_bayes"  # 'naive_bayes' or 'roberta'
    roberta_model_path: Optional[str] = None  # Path to RoBERTa model (required if uncertainty_model='roberta')
    annotator_email: str  # Track intended annotator
    create_overlap: bool = False  # If True, import tasks multiple times for overlap
    overlap_annotator: str  # overlapping annotator


@dg.asset(
    description="Dispatch citation annotations to Label Studio",
    group_name="annotate",
    deps=["load_and_preprocess_datasets"]
)
def dispatch_annotations(
    config: DispatchConfig,
    duckdb: DuckDBResource,
    label_studio: LabelStudioResource,
) -> dg.MaterializeResult:
    """
    Dispatch citations for annotation using configurable sampling strategy.

    Config:
        - n_samples: Number of citations to sample (default: 100)
        - strategy: Sampling strategy - 'random' or 'uncertainty' (default: 'random')
        - project_id: Label Studio project ID (required)
        - preannotate: Whether to include expected labels as pre-annotations (default: False)
        - uncertainty_method: For uncertainty strategy - 'entropy', 'least_confidence', or 'margin' (default: 'entropy')
        - create_overlap: If True, creates duplicate tasks for inter-annotator agreement (default: False)
        - overlap_annotators: List of annotator emails to receive duplicate tasks (only used if create_overlap=True)
    """

    # Get config values
    n_samples = config.n_samples
    strategy = config.strategy
    project_id = config.project_id
    preannotate = config.preannotate
    uncertainty_method = config.uncertainty_method

    if not project_id:
        raise ValueError("project_id must be provided in config")

    logger.info(f"Dispatching {n_samples} citations using '{strategy}' strategy")

    # Load unannotated data from DuckDB
    with duckdb.get_connection() as conn:
        df = conn.execute("SELECT * FROM sciriff_train").df()

    logger.info(f"Loaded {len(df)} citations from database")

    # Get already dispatched citations from Label Studio to avoid re-dispatching
    client = label_studio.get_client()
    all_tasks = client.export_tasks(project_id=project_id, export_type="JSON")

    # Extract citations that have already been dispatched
    dispatched_citations = set()
    for task in all_tasks:
        if 'data' in task and 'citation' in task['data']:
            dispatched_citations.add(task['data']['citation'])

    logger.info(f"Found {len(dispatched_citations)} already dispatched citations")

    # Filter out already dispatched citations
    df_undispatched = df[~df['citation'].isin(dispatched_citations)]
    logger.info(f"Available for dispatch: {len(df_undispatched)} citations")

    if len(df_undispatched) < n_samples:
        logger.warning(
            f"Only {len(df_undispatched)} undispatched citations available, "
            f"but {n_samples} requested. Will dispatch {len(df_undispatched)}."
        )
        n_samples = len(df_undispatched)

    # For uncertainty sampling, get labeled data from Label Studio
    labeled_df = None
    if strategy == "uncertainty":
        # Parse annotations from already exported tasks
        labeled_data = []
        for task in all_tasks:
            if task.get('annotations') and len(task['annotations']) > 0:
                annotation = task['annotations'][0]
                if 'result' in annotation and len(annotation['result']) > 0:
                    intent = annotation['result'][0]['value']['choices'][0]
                    labeled_data.append({
                        'citation': task['data']['citation'],
                        'intent': intent
                    })

        labeled_df = pd.DataFrame(labeled_data)
        logger.info(f"Found {len(labeled_df)} labeled citations from Label Studio")

    # Sample based on strategy (from undispatched citations only)
    if strategy == "random":
        sampled_df = SamplingStrategy.sample_random(df_undispatched, n_samples)
    elif strategy == "uncertainty":
        sampled_df = SamplingStrategy.sample_uncertainty(
            df_undispatched,
            n_samples,
            labeled_df=labeled_df,
            uncertainty_method=uncertainty_method,
            model_type=config.uncertainty_model,
            model_path=config.roberta_model_path
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose 'random' or 'uncertainty'")

    logger.info(f"Sampled {len(sampled_df)} citations")

    # Dispatch to Label Studio using client's high-level method
    response = client.dispatch_citations(
        project_id=project_id,
        citations_df=sampled_df,
        preannotate=preannotate
    )

    logger.info(f"Successfully dispatched {len(sampled_df)} tasks to project {project_id}")

    # If creating overlap, import the same tasks again for the overlap annotator
    n_overlap_created = 0
    if config.create_overlap and config.overlap_annotator:
        logger.info(f"Creating overlap: importing same tasks for overlap annotator {config.overlap_annotator}")

        overlap_response = client.dispatch_citations(
            project_id=project_id,
            citations_df=sampled_df,
            preannotate=preannotate
        )
        n_overlap_created = len(sampled_df)

        logger.info(f"Created {n_overlap_created} overlapping tasks for {config.overlap_annotator}")

    # Build metadata
    metadata = {
        "n_tasks_dispatched": dg.MetadataValue.int(len(sampled_df)),
        "strategy": dg.MetadataValue.text(strategy),
        "project_id": dg.MetadataValue.int(project_id),
        "preannotated": dg.MetadataValue.bool(preannotate),
        "intended_annotator": dg.MetadataValue.text(config.annotator_email),
        "annotators": dg.MetadataValue.md(
            "\n".join([f"- {email}" for email in client.annotators.keys()])
        )
    }

    if config.create_overlap:
        metadata["overlap_created"] = dg.MetadataValue.bool(True)
        metadata["n_overlap_tasks"] = dg.MetadataValue.int(n_overlap_created)
        metadata["overlap_annotator"] = dg.MetadataValue.text(config.overlap_annotator)

    if strategy == "uncertainty" and labeled_df is not None:
        metadata["n_labeled_samples"] = dg.MetadataValue.int(len(labeled_df))
        metadata["uncertainty_method"] = dg.MetadataValue.text(uncertainty_method)

    return dg.MaterializeResult(metadata=metadata)
