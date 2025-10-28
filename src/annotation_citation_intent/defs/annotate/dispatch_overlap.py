"""
Assign overlapping tasks to multiple annotators for inter-annotator agreement measurement.

Uses Label Studio's task assignment API to assign the same tasks to multiple annotators
without creating duplicates.
"""
import dagster as dg
from annotation_citation_intent.defs.resources import LabelStudioResource
import pandas as pd
import os
import random

logger = dg.get_dagster_logger()


class OverlapConfig(dg.Config):
    """Configuration for overlap annotation dispatch"""
    n_overlap: int = 50  # Number of citations to overlap
    source_annotator_id: int = 5  # User ID of source annotator (jonathan.st-onge@uvm.edu)
    target_annotator_id: int = 10  # User ID of target annotator to assign overlapping tasks to
    project_id: int = int(os.getenv("PROJECT_ID", 0))
    sampling_strategy: str = "random"  # How to select which tasks to overlap: 'random', 'recent', 'all'


@dg.asset(
    description="Assign overlapping tasks to multiple annotators for inter-annotator agreement",
    group_name="annotate",
)
def dispatch_overlap_annotations(
    config: OverlapConfig,
    label_studio: LabelStudioResource,
) -> dg.MaterializeResult:
    """
    Assign the same tasks to multiple annotators for measuring inter-annotator agreement.

    Uses Label Studio's bulk_assign API to assign existing tasks from one annotator
    to another annotator without creating duplicates.

    Config:
        - n_overlap: Number of tasks to overlap (default: 50)
        - source_annotator_id: User ID of source annotator whose tasks to use
        - target_annotator_id: User ID of target annotator to assign tasks to
        - project_id: Label Studio project ID (from .env)
        - sampling_strategy: 'random', 'recent', or 'all'
    """

    project_id = config.project_id
    n_overlap = config.n_overlap
    source_annotator_id = config.source_annotator_id
    target_annotator_id = config.target_annotator_id
    strategy = config.sampling_strategy

    logger.info(
        f"Creating overlap: assigning {n_overlap} tasks from annotator {source_annotator_id} "
        f"to annotator {target_annotator_id}"
    )

    # Get client
    client = label_studio.get_client()

    # Export all tasks to find which ones are assigned to source annotator
    all_tasks = client.export_tasks(project_id=project_id, export_type="JSON")
    logger.info(f"Found {len(all_tasks)} total tasks in Label Studio")

    # Filter tasks assigned to source annotator
    source_tasks = []
    for task in all_tasks:
        # Check if task has any annotations from source annotator
        if task.get('annotations'):
            for ann in task['annotations']:
                if ann.get('completed_by', {}).get('id') == source_annotator_id:
                    source_tasks.append(task)
                    break
        # Also check task assignments (if using assignment feature)
        # If no annotations yet, check if task is assigned to source annotator
        elif not task.get('annotations'):
            # Task not yet annotated, we can still use it if needed
            # For now, we'll skip unannotated tasks
            pass

    logger.info(f"Found {len(source_tasks)} tasks from annotator {source_annotator_id}")

    if len(source_tasks) == 0:
        raise ValueError(
            f"No tasks found for source annotator {source_annotator_id}. "
            f"Make sure this annotator has been assigned tasks or has completed annotations."
        )

    # Sample tasks based on strategy
    if strategy == "all":
        selected_tasks = source_tasks[:n_overlap]
    elif strategy == "recent":
        # Sort by task ID (assumes higher ID = more recent)
        sorted_tasks = sorted(source_tasks, key=lambda x: x.get('id', 0), reverse=True)
        selected_tasks = sorted_tasks[:n_overlap]
    elif strategy == "random":
        selected_tasks = random.sample(
            source_tasks,
            min(n_overlap, len(source_tasks))
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    logger.info(f"Selected {len(selected_tasks)} tasks for overlap")

    # Get task IDs to assign
    task_ids = [task['id'] for task in selected_tasks]

    # Create filter for these specific task IDs
    # Using inner_id which is the task ID
    min_id = min(task_ids)
    max_id = max(task_ids)

    filters = {
        "conjunction": "and",
        "items": [
            {"filter": "filter:tasks:id", "operator": "in", "value": task_ids}
        ]
    }

    # Assign tasks to target annotator using bulk_assign
    logger.info(f"Assigning {len(task_ids)} tasks (IDs: {min_id}-{max_id}) to annotator {target_annotator_id}")

    try:
        response = client.client.projects.assignments.bulk_assign(
            id=project_id,
            type='AN',  # AN = Annotator, RE = Reviewer
            users=[target_annotator_id],
            selected_items={"all": True},
            filters=filters
        )
        logger.info(f"Successfully assigned tasks to annotator {target_annotator_id}")
    except Exception as e:
        logger.error(f"Failed to assign tasks: {e}")
        raise ValueError(
            f"Task assignment failed. This feature requires Label Studio Enterprise/Starter. "
            f"Error: {e}"
        )

    return dg.MaterializeResult(
        metadata={
            "n_overlap_assigned": dg.MetadataValue.int(len(selected_tasks)),
            "source_annotator_id": dg.MetadataValue.int(source_annotator_id),
            "target_annotator_id": dg.MetadataValue.int(target_annotator_id),
            "task_ids": dg.MetadataValue.text(f"{min_id} to {max_id} ({len(task_ids)} tasks)"),
            "sampling_strategy": dg.MetadataValue.text(strategy),
            "project_id": dg.MetadataValue.int(project_id),
        }
    )
