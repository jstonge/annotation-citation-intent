import dagster as dg
from annotation_citation_intent.defs.resources import LabelStudioResource

logger = dg.get_dagster_logger()

@dg.asset(
    description="Setup Label Studio project for citation intent annotation",
    group_name="setup"
)
def setup_citation_intent_project(label_studio: LabelStudioResource) -> dg.MaterializeResult:
    """One-off setup for citation intent annotation project"""

    logger.info(f"Creating Label Studio project at {label_studio.url}")

    # Get client from resource
    client = label_studio.get_client()

    # Create project
    project_id = client.create_citation_intent_project(
        title="Citation Intent Annotation"
    )

    logger.info(f"Successfully created project with ID: {project_id}")

    return dg.MaterializeResult(
        metadata={
            "project_id": dg.MetadataValue.int(project_id)
        }
    )
