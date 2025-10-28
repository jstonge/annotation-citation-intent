from dagster_duckdb import DuckDBResource
import dagster as dg
from typing import Optional
from dotenv import load_dotenv
import os
from annotation_citation_intent.clients.label_studio_client import LabelStudioClient

load_dotenv()

database_resource = DuckDBResource(
    database="~/cca.db"
)


class LabelStudioResource(dg.ConfigurableResource):
    """Label Studio client resource"""
    url: str = "https://cclabel.uvm.edu"
    api_key: str

    def get_client(self) -> LabelStudioClient:
        """Get configured Label Studio client"""
        return LabelStudioClient(url=self.url, api_key=self.api_key)


label_studio_resource = LabelStudioResource(
    url=os.getenv("LABEL_STUDIO_URL", "https://cclabel.uvm.edu"),
    api_key=os.getenv("LABEL_STUDIO_API_KEY", "")
)

@dg.definitions
def resources():
    return dg.Definitions(
        resources={
            "duckdb": database_resource,
            "label_studio": label_studio_resource,
        }
    )
