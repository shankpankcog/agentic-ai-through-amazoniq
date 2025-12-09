# Databricks notebook source
# Configuration for Agentic Chatbot

# Vector Search Configuration
VECTOR_SEARCH_ENDPOINT = "your_vector_search_endpoint"
VECTOR_INDEX_NAME = "your_catalog.your_schema.unstructured_docs_index"
EMBEDDING_MODEL = "databricks-bge-large-en"

# Database Configuration
CATALOG_NAME = "your_catalog"
SCHEMA_NAME = "your_schema"
STRUCTURED_TABLES = ["table1", "table2", "table3"]

# Memory Configuration
MEMORY_TABLE = f"{CATALOG_NAME}.{SCHEMA_NAME}.chat_memory"

# CSV Metadata Path (column descriptions)
COLUMN_METADATA_CSV = "/Workspace/Users/your_user/column_metadata.csv"

# LLM Configuration
LLM_ENDPOINT = "databricks-meta-llama-3-1-70b-instruct"

# Storage Configuration
UNSTRUCTURED_DATA_PATH = "/Workspace/Users/your_user/documents"  # or s3://bucket/path
SOURCE_TABLE = f"{CATALOG_NAME}.{SCHEMA_NAME}.unstructured_source"
