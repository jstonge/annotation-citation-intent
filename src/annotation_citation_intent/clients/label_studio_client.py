"""
Label Studio Client for Citation Intent Annotation
Uses the official Label Studio Python SDK
"""
from label_studio_sdk import LabelStudio 
from typing import List, Dict, Optional
import httpx
import pandas as pd


class LabelStudioClient:
    def __init__(self, url: str, api_key: str, annotators: Optional[Dict[str, int]] = None):
        """
        Initialize Label Studio client.

        Args:
            url: Label Studio URL (e.g., 'https://cclabel.uvm.edu')
            api_key: API key for authentication
            annotators: Dict mapping annotator emails to their IDs
                       e.g., {'user@example.com': 12345}
        """
        self.url = url
        self.api_key = api_key
        self.annotators = annotators or {
            'jonathan.st-onge@uvm.edu': 5,
            'jlovato@uvm.edu': 10,
            'achawla1@uvm.edu': 1,
            'parisa.suchdev@uvm.edu': 4
        }
        self.client = LabelStudio(base_url=url, api_key=api_key, httpx_client=httpx.Client(verify=False))

    def create_citation_intent_project(
        self,
        title: str = "Citation Intent Annotation"
    ) -> int:
        """
        Create a Label Studio project for citation intent classification.

        Args:
            title: Project title

        Returns:
            Project ID
        """
        # Define labeling interface
        label_config = '''
        <View>
          <Header value="Citation Intent Classification"/>
          <Text name="citation" value="$citation"/>
          <Choices name="intent" toName="citation" choice="single" required="true">
            <Choice value="Background"/>
            <Choice value="Extends"/>
            <Choice value="Uses"/>
            <Choice value="Motivation"/>
            <Choice value="CompareOrContrast"/>
            <Choice value="FutureWork"/>
          </Choices>
        </View>
        '''

        # Create project using new SDK
        project = self.client.projects.create(
            title=title,
            label_config=label_config
        )

        print(f"✓ Created project '{title}' with ID: {project.id}")
        return project.id

    def import_tasks(
        self,
        project_id: int,
        tasks: List[Dict],
        preannotated_from_fields: Optional[List[str]] = None,
        return_task_ids: bool = False
    ) -> Dict:
        """
        Import tasks to a Label Studio project.

        Args:
            project_id: Label Studio project ID
            tasks: List of task dictionaries with format:
                   [{"citation": "text here", ...}, ...]
                   Keys should match variables in the labeling config (e.g., $citation)
            preannotated_from_fields: Optional list of field names to use as pre-annotations
            return_task_ids: Whether to return the created task IDs

        Returns:
            Response from Label Studio API

        Example:
            tasks = [
                {"citation": "Example citation text 1"},
                {"citation": "Example citation text 2"}
            ]
            client.import_tasks(project_id=123, tasks=tasks)
        """
        # Import tasks using new SDK - create individual tasks
        task_ids = []
        for task_data in tasks:
            task = self.client.tasks.create(
                project=project_id,
                data=task_data
            )
            task_ids.append(task.id)

        print(f"✓ Imported {len(tasks)} tasks to project {project_id}")

        if return_task_ids:
            return {"task_count": len(tasks), "task_ids": task_ids}
        return {"task_count": len(tasks)}

    def export_tasks(self, project_id: int, export_type: str = "JSON"):
        """
        Export annotations from a project.

        Args:
            project_id: Label Studio project ID
            export_type: Export format (JSON, CSV, etc.)

        Returns:
            Exported data
        """
        return self.client.projects.exports.as_json(project_id)
        
    def prepare_citation_tasks(self, df: pd.DataFrame) -> List[Dict]:
        """
        Convert DataFrame to Label Studio task format for citation annotation.

        Args:
            df: DataFrame with 'citation' column (required)
                Optional columns: 'output', 'metadata'

        Returns:
            List of task dictionaries ready for import
        """
        tasks = []
        for idx, row in df.iterrows():
            task = {
                "citation": row['citation']
            }
            # Add metadata if available
            if 'output' in row and pd.notna(row['output']):
                task['expected_intent'] = row['output']
            if 'metadata' in row and pd.notna(row['metadata']):
                task['metadata'] = row['metadata']

            tasks.append(task)

        return tasks

    def dispatch_citations(
        self,
        project_id: int,
        citations_df: pd.DataFrame,
        preannotate: bool = False
    ) -> Dict:
        """
        High-level method to prepare and dispatch citation tasks to Label Studio.

        Args:
            project_id: Label Studio project ID
            citations_df: DataFrame with sampled citations (must have 'citation' column)
            preannotate: Whether to use 'expected_intent' as pre-annotations

        Returns:
            Response from Label Studio import API

        Example:
            # Prepare your sampled data
            sampled_df = df.sample(100)

            # Dispatch to Label Studio
            response = client.dispatch_citations(
                project_id=123,
                citations_df=sampled_df,
                preannotate=False
            )
        """
        # Prepare tasks
        tasks = self.prepare_citation_tasks(citations_df)

        # Import to Label Studio
        preannotated_fields = ["expected_intent"] if preannotate else None
        response = self.import_tasks(
            project_id=project_id,
            tasks=tasks,
            preannotated_from_fields=preannotated_fields,
            return_task_ids=True
        )

        print(f"✓ Dispatched {len(tasks)} citations to {len(self.annotators)} annotator(s)")
        return response
