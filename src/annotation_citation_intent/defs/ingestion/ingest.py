import dagster as dg
from dagster_duckdb import DuckDBResource
from datasets import load_dataset
import re

logger = dg.get_dagster_logger()

@dg.asset(
        description="Loading SciRIFF data",
        kinds={"duckdb"},
        group_name="ingestion"
    )
def load_and_preprocess_datasets(duckdb: DuckDBResource) -> dg.MaterializeResult:  
    logger.info("="*60)
    logger.info("LOADING SCIRIFF DATASET")
    logger.info("="*60)
    
    dataset = load_dataset("allenai/SciRIFF", "4096")

    logger.info(f"Dataset splits: {dataset.keys()}")
    logger.info(f"Full train size: {len(dataset['train'])}")
    logger.info(f"Full validation size: {len(dataset['validation'])}")

    # Apply filter - citation classification only
    # Filter OUT multi-label tasks (those with JSON array outputs)
    filtered_train = dataset['train'].filter(
        lambda x: 'classification' in x['metadata']['task_family'].lower() and
                'citation' in x['input'].lower() and
                not x['output'].strip().startswith('[')
    )

    filtered_val = dataset['validation'].filter(
        lambda x: 'classification' in x['metadata']['task_family'].lower() and
                'citation' in x['input'].lower() and
                not x['output'].strip().startswith('[')
    )

    logger.info(f"Filtered train: {len(filtered_train)} (citation classification only)")
    logger.info(f"Filtered val: {len(filtered_val)}")

    def extract_citation_sentence(text):
        """Extract just the citation sentence, handling different formats"""
        try:
            # Try format with "Context with Citation:" (used in <cite> tag format)
            if "Context with Citation:" in text:
                citation = text.split("Context with Citation:")[1].strip()
            # Try format with "Citation Sentence:" label
            elif "Citation Sentence:" in text:
                citation = text.split("Citation Sentence:")[1]
                # Stop at next section if it exists
                if "Context after the citation:" in citation:
                    citation = citation.split("Context after the citation:")[0]
                citation = citation.strip()
            # Try format with "Citation sentence:" (lowercase 's')
            elif "Citation sentence:" in text:
                citation = text.split("Citation sentence:")[1].strip()
            else:
                # If no clear marker, return as is
                return text

            # Remove extra spaces around punctuation
            citation = re.sub(r'\s+([.,;:!?)])', r'\1', citation)  # Remove space before punctuation
            citation = re.sub(r'([(])\s+', r'\1', citation)  # Remove space after opening paren
            return citation
        except Exception as e:
            logger.warning(f"Failed to extract citation: {e}")
            return text

    filtered_train = filtered_train.map(lambda x: {'citation': extract_citation_sentence(x['input'])}).to_pandas()
    filtered_val = filtered_val.map(lambda x: {'citation': extract_citation_sentence(x['input'])}).to_pandas()

    with duckdb.get_connection() as conn:
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE sciriff_train as (
                SELECT * FROM filtered_train
            )
            """
        )
        
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE sciriff_val as (
                SELECT * FROM filtered_val
            )
            """
        )
    
    
    #####################################
    #                                   #
    # Get schema and stats for metadata #
    #                                   #
    #####################################


    with duckdb.get_connection() as conn:
        # Get table schema using PyArrow
        table_arrow = conn.execute("SELECT * FROM sciriff_train LIMIT 0").arrow()

    return dg.MaterializeResult(
        metadata={
            "table_schema": dg.MetadataValue.table_schema(
                dg.TableSchema(
                    columns=[
                        dg.TableColumn(field.name, str(field.type))
                        for field in table_arrow.schema
                    ]
                )
            )
        }
    )

