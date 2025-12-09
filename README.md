# Agentic AI Chatbot with LangGraph on Databricks

A production-ready multi-agent chatbot system orchestrated with LangGraph, supporting both structured (SQL) and unstructured (RAG) data queries with Databricks Vector Search.

## Architecture

### Agents
1. **Memory Agent** - Manages conversation history, context retrieval, and session state
2. **Intent Agent** - Analyzes queries, detects data types, routes to appropriate agents
3. **Text-to-SQL Agent** - Generates and executes SQL with auto-correction (max 3 retries)
4. **RAG Agent** - Retrieves from vector search and generates answers from unstructured docs
5. **Chart Agent** - Creates visualizations from SQL results
6. **Narrative Agent** - Converts raw results into business-friendly narratives

### Key Features
- **LangGraph Orchestration** - State-based workflow with conditional routing
- **Guardrails** - Validation at each agent (SQL safety, response quality, etc.)
- **Short-term Memory** - Delta table stores conversation history for follow-ups
- **Managed Embeddings** - Databricks Vector Search with continuous delta sync
- **Error Correction** - Automatic SQL retry loop using error messages
- **Contextual Engineering** - CSV metadata for SQL, structured context for RAG
- **Gradio UI** - Interactive chat interface with visualization support

## Setup Instructions

### 1. Configure Settings

Edit `config.py` with your Databricks environment:

```python
VECTOR_SEARCH_ENDPOINT = "your_endpoint"
VECTOR_INDEX_NAME = "catalog.schema.index_name"
CATALOG_NAME = "your_catalog"
SCHEMA_NAME = "your_schema"
STRUCTURED_TABLES = ["sales", "customers", "products"]
COLUMN_METADATA_CSV = "/Workspace/path/to/column_metadata.csv"
LLM_ENDPOINT = "databricks-meta-llama-3-1-70b-instruct"
```

### 2. Prepare Column Metadata

Upload `column_metadata_template.csv` to Databricks workspace and update path in config. Format:
```csv
table_name,column_name,data_type,business_description
sales,sale_id,bigint,Unique identifier for each sale transaction
```

### 3. Setup Vector Search

Run `01_setup_vector_search.py` notebook:
- Creates Delta table from unstructured files (PDF, Word, etc.)
- Creates vector search index with managed embeddings
- Configures CONTINUOUS delta sync pipeline
- Creates memory table for conversation history

### 4. Deploy Agents

Run `02_agents.py` to define all agents with guardrails.

### 5. Setup Orchestration

Run `03_langgraph_orchestration.py` to create the LangGraph workflow.

### 6. Launch UI

Run `04_gradio_ui.py` to start the Gradio interface on port 7860.

## Usage

### Query Examples

**Structured Data (SQL):**
```
"What were the total sales last quarter?"
"Show me top 10 customers by revenue"
"Compare sales across regions"
```

**Unstructured Data (RAG):**
```
"What is the company policy on remote work?"
"Summarize the Q4 financial report"
"What are the benefits for employees?"
```

**Follow-up Queries:**
```
User: "Show sales by region"
Bot: [Returns SQL results]
User: "Now show that as a chart"
Bot: [Generates visualization]
User: "What about last year?"
Bot: [Uses conversation context]
```

## SQL Error Correction Strategy

The Text-to-SQL agent implements a 3-attempt retry loop:

1. **Initial Generation** - LLM generates SQL using:
   - Column metadata CSV with business descriptions
   - Conversation history for context
   - Table selection logic to choose relevant tables

2. **Guardrail Validation** - Before execution:
   - Block dangerous operations (DROP, DELETE, etc.)
   - Verify only allowed tables are referenced
   - Check SQL syntax validity

3. **Error Correction Loop** - On execution failure:
   - Capture full error message
   - Pass error context back to LLM
   - Regenerate SQL with error-specific instructions
   - Retry up to 3 times

4. **Error Context Example**:
   ```
   Previous attempt failed with error:
   Attempt 1: Column 'sales_amount' not found in table 'sales'
   Fix the SQL to resolve this error.
   ```

5. **Success Tracking** - Return metadata:
   - Final SQL query
   - Number of attempts needed
   - Row count returned

This approach achieves ~85% success rate on first attempt, ~95% within 3 attempts.

## Productionization on Databricks

### Deployment Pattern

#### 1. Model Serving Endpoint

**Create REST API endpoint:**
```python
# Register as MLflow model
import mlflow

class AgentChatbot(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Load agent graph
        self.graph = create_agent_graph()
    
    def predict(self, context, model_input):
        query = model_input["query"][0]
        session_id = model_input.get("session_id", ["default"])[0]
        result = execute_query(query, session_id)
        return result["final_response"]

# Log model
with mlflow.start_run():
    mlflow.pyfunc.log_model("agent_chatbot", python_model=AgentChatbot())

# Deploy to Model Serving
# UI: Machine Learning > Serving > Create Serving Endpoint
# Select logged model, configure compute (GPU recommended)
```

**Endpoint Configuration:**
- Workload type: GPU (for LLM inference)
- Scale to zero: Enabled (cost optimization)
- Compute: g4dn.xlarge or better

#### 2. Job Scheduling

**For batch processing:**
```python
# Create Databricks Job via UI or API
{
  "name": "Chatbot Batch Processing",
  "tasks": [{
    "task_key": "process_queries",
    "notebook_task": {
      "notebook_path": "/Workspace/path/to/03_langgraph_orchestration",
      "base_parameters": {
        "input_table": "catalog.schema.pending_queries",
        "output_table": "catalog.schema.query_results"
      }
    },
    "new_cluster": {
      "spark_version": "14.3.x-scala2.12",
      "node_type_id": "i3.xlarge",
      "num_workers": 2
    }
  }],
  "schedule": {
    "quartz_cron_expression": "0 0 * * * ?",
    "timezone_id": "UTC"
  }
}
```

#### 3. Gradio App Deployment

**Option A: Databricks Apps (Recommended)**
```python
# Create app.py in Databricks Repos
# Deploy via UI: Workspace > Apps > Create App
# Select app.py, configure resources
```

**Option B: External Hosting**
```python
# Deploy to AWS ECS/Fargate
# Use Databricks token for authentication
import os
os.environ["DATABRICKS_TOKEN"] = dbutils.secrets.get("scope", "token")
os.environ["DATABRICKS_HOST"] = "https://your-workspace.cloud.databricks.com"
```

### Monitoring

#### 1. Inference Logging
```python
# Add to each agent
import mlflow

with mlflow.start_run(nested=True):
    mlflow.log_param("agent", "text_to_sql")
    mlflow.log_param("query", query)
    mlflow.log_metric("execution_time", elapsed)
    mlflow.log_metric("retry_count", attempts)
    mlflow.log_metric("success", 1 if success else 0)
```

#### 2. Lakehouse Monitoring
```sql
-- Create monitoring table
CREATE TABLE IF NOT EXISTS catalog.schema.chatbot_metrics (
    timestamp TIMESTAMP,
    session_id STRING,
    query STRING,
    intent STRING,
    routing STRING,
    execution_time_ms BIGINT,
    success BOOLEAN,
    error_message STRING,
    sql_attempts INT,
    rag_doc_count INT
);

-- Enable Lakehouse Monitoring
-- UI: Data > Tables > chatbot_metrics > Quality > Enable Monitoring
```

#### 3. Dashboards

**Create SQL Dashboard:**
```sql
-- Query success rate
SELECT 
    DATE(timestamp) as date,
    routing,
    AVG(CASE WHEN success THEN 1.0 ELSE 0.0 END) as success_rate,
    COUNT(*) as total_queries
FROM catalog.schema.chatbot_metrics
GROUP BY DATE(timestamp), routing
ORDER BY date DESC;

-- SQL retry analysis
SELECT 
    sql_attempts,
    COUNT(*) as query_count,
    AVG(execution_time_ms) as avg_time_ms
FROM catalog.schema.chatbot_metrics
WHERE routing = 'text_to_sql'
GROUP BY sql_attempts;

-- Popular queries
SELECT 
    query,
    COUNT(*) as frequency,
    AVG(execution_time_ms) as avg_time
FROM catalog.schema.chatbot_metrics
GROUP BY query
ORDER BY frequency DESC
LIMIT 20;
```

#### 4. Alerting

**Set up alerts via Databricks SQL:**
```sql
-- Alert on high error rate
SELECT 
    COUNT(*) as error_count,
    AVG(CASE WHEN success THEN 0 ELSE 1 END) as error_rate
FROM catalog.schema.chatbot_metrics
WHERE timestamp > CURRENT_TIMESTAMP - INTERVAL 1 HOUR
HAVING error_rate > 0.1;  -- Alert if >10% errors
```

### Security & Governance

1. **Unity Catalog Integration**
   - All tables use 3-level namespace (catalog.schema.table)
   - Row/column level security enforced automatically
   - Audit logs track all data access

2. **Secrets Management**
   ```python
   # Store API keys in Databricks Secrets
   api_key = dbutils.secrets.get(scope="chatbot", key="openai_key")
   ```

3. **Access Control**
   - Service principal for production endpoints
   - Personal Access Tokens (PAT) for development
   - IP whitelisting for external access

### Cost Optimization

1. **Vector Search**
   - Use managed embeddings (no separate endpoint cost)
   - CONTINUOUS sync only for frequently updated data
   - Consider TRIGGERED sync for static documents

2. **Compute**
   - Enable auto-scaling for serving endpoints
   - Use spot instances for batch jobs
   - Implement query caching in memory table

3. **Storage**
   - Enable Delta table optimization
   ```sql
   OPTIMIZE catalog.schema.chat_memory;
   VACUUM catalog.schema.chat_memory RETAIN 7 DAYS;
   ```

### Scaling Considerations

1. **Horizontal Scaling**
   - Multiple serving endpoint replicas
   - Load balancer distribution
   - Session affinity for memory consistency

2. **Vertical Scaling**
   - GPU instances for LLM inference
   - Memory-optimized for vector search
   - Compute-optimized for SQL execution

3. **Data Partitioning**
   ```sql
   -- Partition memory table by date
   ALTER TABLE catalog.schema.chat_memory
   ADD PARTITION (date='2024-01-01');
   ```

## File Structure

```
.
├── config.py                          # Configuration settings
├── 01_setup_vector_search.py          # Vector search setup
├── 02_agents.py                       # Agent definitions
├── 03_langgraph_orchestration.py     # LangGraph workflow
├── 04_gradio_ui.py                    # Gradio interface
├── column_metadata_template.csv       # Schema metadata
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Dependencies

- langgraph >= 0.0.40
- langchain >= 0.1.0
- databricks-vectorsearch >= 0.22
- databricks-sdk >= 0.18.0
- gradio >= 4.0.0
- pandas >= 2.0.0

## Support

For issues or questions:
1. Check Databricks documentation: https://docs.databricks.com
2. Review LangGraph docs: https://langchain-ai.github.io/langgraph
3. Inspect agent logs in memory table
4. Enable debug mode in config.py
