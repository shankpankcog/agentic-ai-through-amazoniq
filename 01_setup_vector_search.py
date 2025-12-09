# Databricks notebook source
# MAGIC %md
# MAGIC # Setup Vector Search with Managed Embeddings and Continuous Delta Sync

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
from pyspark.sql.functions import col, monotonically_increasing_id
import config

# COMMAND ----------

# Initialize Vector Search Client
vsc = VectorSearchClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Prepare Source Delta Table with Unstructured Data

# COMMAND ----------

def ingest_unstructured_data(source_path: str):
    """
    Ingest unstructured files (PDF, Word, etc.) from workspace or S3
    Storage-location agnostic implementation
    """
    from pyspark.sql.types import StructType, StructField, StringType, BinaryType
    
    # Read files - works for both /Workspace and s3:// paths
    df = spark.read.format("binaryFile").load(source_path)
    
    # Extract text based on file type
    from pyspark.sql.functions import udf
    import io
    
    @udf(returnType=StringType())
    def extract_text(content, path):
        """Extract text from PDF or Word files"""
        try:
            if path.endswith('.pdf'):
                import PyPDF2
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
                return " ".join([page.extract_text() for page in pdf_reader.pages])
            elif path.endswith(('.docx', '.doc')):
                import docx
                doc = docx.Document(io.BytesIO(content))
                return " ".join([para.text for para in doc.paragraphs])
            else:
                return content.decode('utf-8', errors='ignore')
        except Exception as e:
            return f"Error extracting: {str(e)}"
    
    # Process and create source table
    processed_df = df.select(
        monotonically_increasing_id().alias("id"),
        col("path").alias("source_path"),
        extract_text(col("content"), col("path")).alias("text"),
        col("modificationTime").alias("timestamp")
    )
    
    # Write to Delta table with CONTINUOUS sync support
    processed_df.write.format("delta").mode("overwrite").saveAsTable(config.SOURCE_TABLE)
    
    # Enable Change Data Feed for continuous sync
    spark.sql(f"ALTER TABLE {config.SOURCE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    
    return processed_df

# Ingest data
df = ingest_unstructured_data(config.UNSTRUCTURED_DATA_PATH)
display(df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create Vector Search Index with Managed Embeddings

# COMMAND ----------

def create_vector_index():
    """
    Create Databricks Vector Search Index with:
    - Managed embeddings
    - Delta sync with CONTINUOUS pipeline
    """
    try:
        # Create index with managed embeddings and continuous sync
        index = vsc.create_delta_sync_index(
            endpoint_name=config.VECTOR_SEARCH_ENDPOINT,
            index_name=config.VECTOR_INDEX_NAME,
            source_table_name=config.SOURCE_TABLE,
            pipeline_type="CONTINUOUS",  # Continuous delta sync
            primary_key="id",
            embedding_source_column="text",  # Column to embed
            embedding_model_endpoint_name=config.EMBEDDING_MODEL  # Managed embeddings
        )
        print(f"✓ Vector index created: {config.VECTOR_INDEX_NAME}")
        return index
    except Exception as e:
        if "already exists" in str(e):
            print(f"Index already exists: {config.VECTOR_INDEX_NAME}")
            return vsc.get_index(config.VECTOR_SEARCH_ENDPOINT, config.VECTOR_INDEX_NAME)
        raise e

index = create_vector_index()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Get Index and Test Similarity Search

# COMMAND ----------

def get_vector_index():
    """Get existing vector search index"""
    return vsc.get_index(
        endpoint_name=config.VECTOR_SEARCH_ENDPOINT,
        index_name=config.VECTOR_INDEX_NAME
    )

def similarity_search(query: str, num_results: int = 5):
    """
    Run similarity search on vector index
    Returns relevant documents with scores
    """
    index = get_vector_index()
    
    results = index.similarity_search(
        query_text=query,
        columns=["id", "text", "source_path"],
        num_results=num_results
    )
    
    return results

# Test similarity search
test_query = "What is the company policy on remote work?"
results = similarity_search(test_query)
print(f"Search results for: '{test_query}'")
display(results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Setup Memory Table for Short-term Conversation History

# COMMAND ----------

def create_memory_table():
    """Create Delta table for storing conversation history"""
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {config.MEMORY_TABLE} (
            session_id STRING,
            message_id STRING,
            timestamp TIMESTAMP,
            role STRING,
            content STRING,
            metadata STRING
        )
        USING DELTA
        TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)
    print(f"✓ Memory table created: {config.MEMORY_TABLE}")

create_memory_table()

# COMMAND ----------

print("✓ Vector Search setup complete!")
print(f"  - Index: {config.VECTOR_INDEX_NAME}")
print(f"  - Pipeline: CONTINUOUS")
print(f"  - Embeddings: Managed ({config.EMBEDDING_MODEL})")
print(f"  - Memory: {config.MEMORY_TABLE}")
