# Databricks notebook source
# MAGIC %md
# MAGIC # Agent Definitions with Guardrails

# COMMAND ----------

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
from langchain_databricks import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
import pandas as pd
import json
import sqlparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import config

# COMMAND ----------

# Initialize LLM
llm = ChatDatabricks(endpoint=config.LLM_ENDPOINT, temperature=0.1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Guardrails

# COMMAND ----------

class Guardrails:
    """Validation and safety checks for agent outputs"""
    
    @staticmethod
    def validate_intent(intent: str, data_type: str) -> bool:
        """Validate intent classification"""
        valid_intents = ["query", "follow_up", "clarification", "greeting"]
        valid_data_types = ["structured", "unstructured", "mixed", "unknown"]
        return intent in valid_intents and data_type in valid_data_types
    
    @staticmethod
    def validate_sql(sql: str, allowed_tables: List[str]) -> tuple[bool, str]:
        """Validate SQL query for safety and correctness"""
        sql_lower = sql.lower()
        
        # Block dangerous operations
        dangerous_keywords = ["drop", "delete", "truncate", "alter", "create", "insert", "update"]
        if any(kw in sql_lower for kw in dangerous_keywords):
            return False, "SQL contains forbidden operations"
        
        # Check for valid tables only
        parsed = sqlparse.parse(sql)
        if not parsed:
            return False, "Invalid SQL syntax"
        
        # Extract table names
        from sqlparse.sql import IdentifierList, Identifier
        from sqlparse.tokens import Keyword, DML
        
        tables_in_query = []
        for stmt in parsed:
            for token in stmt.tokens:
                if isinstance(token, Identifier):
                    tables_in_query.append(token.get_real_name())
        
        # Validate tables exist in allowed list
        for table in tables_in_query:
            if table and table not in allowed_tables:
                return False, f"Table '{table}' not in allowed list"
        
        return True, "Valid"
    
    @staticmethod
    def validate_rag_response(response: str, min_length: int = 10) -> bool:
        """Validate RAG response quality"""
        if not response or len(response.strip()) < min_length:
            return False
        if "I don't know" in response and len(response) < 50:
            return False
        return True
    
    @staticmethod
    def validate_chart_config(config_dict: Dict) -> bool:
        """Validate chart configuration"""
        required_keys = ["chart_type", "x_column", "y_column"]
        return all(k in config_dict for k in required_keys)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Memory Manager

# COMMAND ----------

class MemoryManager:
    """Manage short-term conversation memory using Delta table"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.memory_table = config.MEMORY_TABLE
    
    def add_message(self, role: str, content: str, metadata: Dict = None):
        """Add message to memory"""
        from datetime import datetime
        import uuid
        
        data = [{
            "session_id": self.session_id,
            "message_id": str(uuid.uuid4()),
            "timestamp": datetime.now(),
            "role": role,
            "content": content,
            "metadata": json.dumps(metadata or {})
        }]
        
        df = spark.createDataFrame(data)
        df.write.format("delta").mode("append").saveAsTable(self.memory_table)
    
    def get_recent_history(self, limit: int = 10) -> List[Dict]:
        """Retrieve recent conversation history"""
        query = f"""
            SELECT role, content, timestamp, metadata
            FROM {self.memory_table}
            WHERE session_id = '{self.session_id}'
            ORDER BY timestamp DESC
            LIMIT {limit}
        """
        df = spark.sql(query)
        return [row.asDict() for row in df.collect()][::-1]  # Reverse to chronological
    
    def get_context_string(self, limit: int = 5) -> str:
        """Get formatted context string for LLM"""
        history = self.get_recent_history(limit)
        return "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Memory Agent

# COMMAND ----------

class MemoryAgent:
    """Dedicated agent for managing conversation memory and context"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.memory_table = config.MEMORY_TABLE
        self.long_term_table = f"{config.MEMORY_TABLE}_long_term"
        self.executor = ThreadPoolExecutor(max_workers=2)
        self._long_term_cache = None
    
    def store_message(self, role: str, content: str, metadata: Dict = None) -> Dict[str, Any]:
        """Store a message in memory"""
        from datetime import datetime
        import uuid
        
        message_id = str(uuid.uuid4())
        timestamp = datetime.now()
        
        data = [{
            "session_id": self.session_id,
            "message_id": message_id,
            "timestamp": timestamp,
            "role": role,
            "content": content,
            "metadata": json.dumps(metadata or {})
        }]
        
        df = spark.createDataFrame(data)
        df.write.format("delta").mode("append").saveAsTable(self.memory_table)
        
        return {
            "message_id": message_id,
            "timestamp": timestamp,
            "stored": True
        }
    
    def retrieve_context(self, limit: int = 10, role_filter: str = None) -> List[Dict]:
        """Synchronously retrieve SHORT-TERM memory (recent conversation)"""
        
        role_clause = f"AND role = '{role_filter}'" if role_filter else ""
        
        query = f"""
            SELECT role, content, timestamp, metadata
            FROM {self.memory_table}
            WHERE session_id = '{self.session_id}'
            {role_clause}
            ORDER BY timestamp DESC
            LIMIT {limit}
        """
        
        df = spark.sql(query)
        return [row.asDict() for row in df.collect()][::-1]
    
    def retrieve_long_term_async(self, query_context: str = None) -> 'Future':
        """Asynchronously retrieve LONG-TERM memory (historical patterns)"""
        
        def _fetch_long_term():
            try:
                # Retrieve session summaries and patterns
                query = f"""
                    SELECT summary, key_topics, interaction_count, last_updated
                    FROM {self.long_term_table}
                    WHERE session_id = '{self.session_id}'
                    ORDER BY last_updated DESC
                    LIMIT 5
                """
                df = spark.sql(query)
                results = [row.asDict() for row in df.collect()]
                
                # Cache for reuse
                self._long_term_cache = results
                return results
            except Exception as e:
                print(f"Long-term memory retrieval failed: {e}")
                return []
        
        # Submit async task
        future = self.executor.submit(_fetch_long_term)
        return future
    
    def get_formatted_context(self, limit: int = 5, include_metadata: bool = False, 
                             include_long_term: bool = False) -> str:
        """Get formatted context string for LLM prompts (SYNC short-term)"""
        
        # SYNC: Get short-term memory immediately
        history = self.retrieve_context(limit)
        
        context_parts = []
        
        # Add long-term context if available from cache
        if include_long_term and self._long_term_cache:
            context_parts.append("[Long-term Context]")
            for lt_mem in self._long_term_cache[:2]:
                context_parts.append(f"Previous topics: {lt_mem.get('key_topics', 'N/A')}")
                context_parts.append(f"Summary: {lt_mem.get('summary', 'N/A')}")
            context_parts.append("\n[Recent Conversation]")
        
        # Add short-term memory
        if include_metadata:
            context_parts.extend([
                f"{msg['role']}: {msg['content']} [Meta: {msg['metadata']}]"
                for msg in history
            ])
        else:
            context_parts.extend([f"{msg['role']}: {msg['content']}" for msg in history])
        
        return "\n".join(context_parts)
    
    def get_last_query(self) -> Optional[str]:
        """Get the last user query"""
        history = self.retrieve_context(limit=1, role_filter="user")
        return history[0]["content"] if history else None
    
    def summarize_session(self) -> Dict[str, Any]:
        """Summarize the current session"""
        query = f"""
            SELECT 
                COUNT(*) as message_count,
                COUNT(CASE WHEN role = 'user' THEN 1 END) as user_messages,
                COUNT(CASE WHEN role = 'assistant' THEN 1 END) as assistant_messages,
                MIN(timestamp) as session_start,
                MAX(timestamp) as last_activity
            FROM {self.memory_table}
            WHERE session_id = '{self.session_id}'
        """
        
        result = spark.sql(query).collect()[0].asDict()
        return result
    
    def clear_session(self) -> bool:
        """Clear all messages for current session"""
        try:
            spark.sql(f"""
                DELETE FROM {self.memory_table}
                WHERE session_id = '{self.session_id}'
            """)
            return True
        except Exception as e:
            print(f"Error clearing session: {e}")
            return False
    
    def consolidate_to_long_term_async(self) -> 'Future':
        """Asynchronously consolidate short-term memory to long-term storage"""
        
        def _consolidate():
            try:
                # Get recent messages for summarization
                recent = self.retrieve_context(limit=50)
                
                if len(recent) < 5:
                    return {"consolidated": False, "reason": "Not enough messages"}
                
                # Use LLM to summarize
                messages_text = "\n".join([f"{m['role']}: {m['content']}" for m in recent])
                
                prompt = f"""Summarize this conversation into key topics and insights.

Conversation:
{messages_text}

Provide JSON:
{{"summary": "...", "key_topics": ["topic1", "topic2"], "insights": "..."}}"""
                
                response = llm.invoke(prompt)
                summary_data = json.loads(response.content)
                
                # Store in long-term table
                from datetime import datetime
                data = [{
                    "session_id": self.session_id,
                    "summary": summary_data.get("summary", ""),
                    "key_topics": json.dumps(summary_data.get("key_topics", [])),
                    "insights": summary_data.get("insights", ""),
                    "interaction_count": len(recent),
                    "last_updated": datetime.now()
                }]
                
                df = spark.createDataFrame(data)
                df.write.format("delta").mode("append").saveAsTable(self.long_term_table)
                
                return {"consolidated": True, "message_count": len(recent)}
                
            except Exception as e:
                print(f"Long-term consolidation failed: {e}")
                return {"consolidated": False, "error": str(e)}
        
        # Submit async task
        future = self.executor.submit(_consolidate)
        return future
    
    def get_hybrid_context(self, short_term_limit: int = 5) -> Dict[str, Any]:
        """Get both short-term (sync) and long-term (async) memory"""
        
        # SYNC: Get short-term immediately
        short_term = self.retrieve_context(short_term_limit)
        
        # ASYNC: Trigger long-term retrieval (non-blocking)
        long_term_future = self.retrieve_long_term_async()
        
        return {
            "short_term": short_term,
            "long_term_future": long_term_future,
            "mode": "hybrid"
        }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Intent Agent

# COMMAND ----------

class IntentAgent:
    """Understands query, detects data type, routes to appropriate agents"""
    
    def __init__(self, llm, memory: MemoryAgent):
        self.llm = llm
        self.memory = memory
        self.guardrails = Guardrails()
    
    def analyze(self, query: str) -> Dict[str, Any]:
        """Analyze user query and determine intent and routing"""
        
        # Get conversation context from Memory Agent
        context = self.memory.get_formatted_context()
        
        prompt = f"""Analyze this user query and provide routing information.

Conversation History:
{context}

Current Query: {query}

Determine:
1. Intent: query, follow_up, clarification, or greeting
2. Data Type: structured (SQL/tables), unstructured (documents), mixed, or unknown
3. Requires Chart: true/false
4. Routing: text_to_sql, rag, both, or none

Respond in JSON:
{{"intent": "...", "data_type": "...", "requires_chart": false, "routing": "...", "reasoning": "..."}}"""

        response = self.llm.invoke(prompt)
        result = json.loads(response.content)
        
        # Guardrail validation
        if not self.guardrails.validate_intent(result["intent"], result["data_type"]):
            result = {"intent": "clarification", "data_type": "unknown", "requires_chart": False, 
                     "routing": "none", "reasoning": "Invalid classification"}
        
        self.memory.store_message("system", f"Intent: {result['intent']}, Routing: {result['routing']}", result)
        return result

# COMMAND ----------

# MAGIC %md
# MAGIC ## Text-to-SQL Agent with Error Correction

# COMMAND ----------

class TextToSQLAgent:
    """Generate and execute SQL queries with auto-correction"""
    
    def __init__(self, llm, memory: MemoryAgent):
        self.llm = llm
        self.memory = memory
        self.guardrails = Guardrails()
        self.max_retries = 3
        
        # Load column metadata for contextual engineering
        self.column_metadata = self._load_column_metadata()
    
    def _load_column_metadata(self) -> pd.DataFrame:
        """Load CSV with column descriptions for context"""
        try:
            return pd.read_csv(config.COLUMN_METADATA_CSV)
        except:
            # Fallback: query information_schema
            query = f"""
                SELECT table_name, column_name, data_type, '' as business_description
                FROM {config.CATALOG_NAME}.information_schema.columns
                WHERE table_schema = '{config.SCHEMA_NAME}'
                AND table_name IN ({','.join([f"'{t}'" for t in config.STRUCTURED_TABLES])})
            """
            return spark.sql(query).toPandas()
    
    def _select_relevant_tables(self, query: str) -> List[str]:
        """Use LLM to select relevant tables based on query"""
        
        table_info = self.column_metadata.groupby('table_name').agg({
            'column_name': lambda x: ', '.join(x),
            'business_description': lambda x: ' | '.join([d for d in x if d])
        }).reset_index()
        
        prompt = f"""Given this query: "{query}"

Available tables and columns:
{table_info.to_string()}

Which tables are needed? Return JSON list: {{"tables": ["table1", "table2"]}}"""

        response = self.llm.invoke(prompt)
        result = json.loads(response.content)
        return result.get("tables", config.STRUCTURED_TABLES)
    
    def generate_sql(self, query: str, error_context: str = None) -> str:
        """Generate SQL with contextual engineering and error correction"""
        
        # Select relevant tables
        relevant_tables = self._select_relevant_tables(query)
        
        # Filter metadata to relevant tables
        relevant_metadata = self.column_metadata[
            self.column_metadata['table_name'].isin(relevant_tables)
        ]
        
        # Build context with business descriptions
        schema_context = ""
        for table in relevant_tables:
            table_cols = relevant_metadata[relevant_metadata['table_name'] == table]
            schema_context += f"\nTable: {config.CATALOG_NAME}.{config.SCHEMA_NAME}.{table}\n"
            for _, row in table_cols.iterrows():
                schema_context += f"  - {row['column_name']} ({row['data_type']}): {row['business_description']}\n"
        
        # Get conversation context from Memory Agent
        conv_context = self.memory.get_formatted_context()
        
        error_section = ""
        if error_context:
            error_section = f"\nPrevious attempt failed with error:\n{error_context}\nFix the SQL to resolve this error.\n"
        
        prompt = f"""Generate a SQL query for this request.

Conversation History:
{conv_context}

Schema Context:
{schema_context}

User Query: {query}
{error_section}

Rules:
- Only SELECT queries
- Use fully qualified table names: {config.CATALOG_NAME}.{config.SCHEMA_NAME}.table_name
- Only use tables and columns from schema context
- Return ONLY the SQL query, no explanation"""

        response = self.llm.invoke(prompt)
        sql = response.content.strip().replace("```sql", "").replace("```", "").strip()
        
        return sql
    
    def execute_with_retry(self, query: str) -> Dict[str, Any]:
        """Execute SQL with automatic error correction loop"""
        
        attempt = 0
        last_error = None
        
        while attempt < self.max_retries:
            try:
                # Generate SQL
                sql = self.generate_sql(query, error_context=last_error)
                
                # Guardrail validation
                is_valid, validation_msg = self.guardrails.validate_sql(sql, config.STRUCTURED_TABLES)
                if not is_valid:
                    return {"success": False, "error": f"SQL validation failed: {validation_msg}", "sql": sql}
                
                # Execute SQL
                result_df = spark.sql(sql).toPandas()
                
                self.memory.store_message("system", f"SQL executed successfully", {"sql": sql, "rows": len(result_df)})
                
                return {
                    "success": True,
                    "sql": sql,
                    "data": result_df,
                    "row_count": len(result_df),
                    "attempts": attempt + 1
                }
                
            except Exception as e:
                attempt += 1
                last_error = f"Attempt {attempt}: {str(e)}"
                
                if attempt >= self.max_retries:
                    self.memory.store_message("system", f"SQL failed after {attempt} attempts", {"error": str(e)})
                    return {
                        "success": False,
                        "error": str(e),
                        "sql": sql if 'sql' in locals() else None,
                        "attempts": attempt
                    }
        
        return {"success": False, "error": "Max retries exceeded"}

# COMMAND ----------

# MAGIC %md
# MAGIC ## RAG Agent with Contextual Engineering

# COMMAND ----------

class RAGAgent:
    """Retrieve and generate answers from unstructured data"""
    
    def __init__(self, llm, memory: MemoryAgent):
        self.llm = llm
        self.memory = memory
        self.guardrails = Guardrails()
        self.vsc = VectorSearchClient()
    
    def retrieve_context(self, query: str, num_results: int = 5) -> List[Dict]:
        """Retrieve relevant documents using vector search"""
        
        index = self.vsc.get_index(
            endpoint_name=config.VECTOR_SEARCH_ENDPOINT,
            index_name=config.VECTOR_INDEX_NAME
        )
        
        results = index.similarity_search(
            query_text=query,
            columns=["id", "text", "source_path"],
            num_results=num_results
        )
        
        return results.get("result", {}).get("data_array", [])
    
    def generate_answer(self, query: str) -> Dict[str, Any]:
        """Generate answer using RAG with contextual engineering"""
        
        # Retrieve relevant documents
        docs = self.retrieve_context(query)
        
        if not docs:
            return {"success": False, "answer": "No relevant documents found.", "sources": []}
        
        # Contextual engineering: structure retrieved context
        context_parts = []
        sources = []
        
        for i, doc in enumerate(docs, 1):
            text = doc.get("text", "")
            source = doc.get("source_path", "Unknown")
            
            # Add contextual metadata
            context_parts.append(f"[Document {i} - Source: {source}]\n{text}\n")
            sources.append(source)
        
        context = "\n".join(context_parts)
        
        # Get conversation history from Memory Agent
        conv_context = self.memory.get_formatted_context()
        
        prompt = f"""Answer the question using the provided documents.

Conversation History:
{conv_context}

Retrieved Documents:
{context}

Question: {query}

Instructions:
- Answer based ONLY on the provided documents
- Cite document numbers when referencing information
- If documents don't contain the answer, say so clearly
- Be concise and accurate"""

        response = self.llm.invoke(prompt)
        answer = response.content
        
        # Guardrail validation
        if not self.guardrails.validate_rag_response(answer):
            answer = "I couldn't generate a satisfactory answer from the available documents."
        
        self.memory.store_message("system", "RAG answer generated", {"sources": sources, "doc_count": len(docs)})
        
        return {
            "success": True,
            "answer": answer,
            "sources": sources,
            "num_docs": len(docs)
        }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chart Agent

# COMMAND ----------

class ChartAgent:
    """Generate chart configurations from SQL results"""
    
    def __init__(self, llm, memory: MemoryAgent):
        self.llm = llm
        self.memory = memory
        self.guardrails = Guardrails()
    
    def generate_chart(self, data: pd.DataFrame, query: str) -> Dict[str, Any]:
        """Generate chart configuration for structured data"""
        
        if data.empty:
            return {"success": False, "error": "No data to visualize"}
        
        # Analyze data structure
        columns = list(data.columns)
        dtypes = {col: str(dtype) for col, dtype in data.dtypes.items()}
        sample = data.head(3).to_dict('records')
        
        prompt = f"""Create a chart configuration for this data.

User Query: {query}

Data Structure:
Columns: {columns}
Types: {dtypes}
Sample: {sample}

Return JSON:
{{
    "chart_type": "bar|line|pie|scatter|table",
    "x_column": "column_name",
    "y_column": "column_name",
    "title": "Chart Title",
    "x_label": "X Axis Label",
    "y_label": "Y Axis Label"
}}"""

        response = self.llm.invoke(prompt)
        config_dict = json.loads(response.content)
        
        # Guardrail validation
        if not self.guardrails.validate_chart_config(config_dict):
            return {"success": False, "error": "Invalid chart configuration"}
        
        self.memory.store_message("system", "Chart config generated", config_dict)
        
        return {
            "success": True,
            "config": config_dict,
            "data": data
        }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Narrative Agent

# COMMAND ----------

class NarrativeAgent:
    """Convert raw results into business-friendly narratives"""
    
    def __init__(self, llm, memory: MemoryAgent):
        self.llm = llm
        self.memory = memory
    
    def generate_narrative(self, query: str, result: Dict[str, Any], result_type: str) -> str:
        """Generate business narrative from results"""
        
        if result_type == "structured":
            data = result.get("data")
            if isinstance(data, pd.DataFrame):
                summary = f"Rows: {len(data)}, Columns: {list(data.columns)}"
                sample = data.head(5).to_string()
            else:
                summary = str(data)
                sample = ""
            
            prompt = f"""Create a business-friendly narrative for this SQL query result.

User Query: {query}
SQL: {result.get('sql', 'N/A')}

Result Summary: {summary}
Sample Data:
{sample}

Write a clear, concise narrative explaining the findings in business terms."""

        else:  # unstructured
            answer = result.get("answer", "")
            sources = result.get("sources", [])
            
            prompt = f"""Enhance this answer into a polished business narrative.

User Query: {query}
Raw Answer: {answer}
Sources: {', '.join(sources)}

Create a professional, well-structured response."""

        response = self.llm.invoke(prompt)
        narrative = response.content
        
        self.memory.store_message("assistant", narrative, {"type": result_type})
        
        return narrative

# COMMAND ----------

# MAGIC %md
# MAGIC ## Memory Agent Node Function

# COMMAND ----------

def create_memory_agent(session_id: str) -> MemoryAgent:
    """Factory function to create Memory Agent"""
    agent = MemoryAgent(session_id)
    
    # Trigger async long-term memory retrieval immediately (non-blocking)
    agent.retrieve_long_term_async()
    
    return agent

def setup_long_term_memory_table():
    """One-time setup for long-term memory table"""
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {config.MEMORY_TABLE}_long_term (
            session_id STRING,
            summary STRING,
            key_topics STRING,
            insights STRING,
            interaction_count INT,
            last_updated TIMESTAMP
        )
        USING DELTA
        TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)
    print(f"✓ Long-term memory table ready: {config.MEMORY_TABLE}_long_term")

# COMMAND ----------

print("✓ All agents defined with guardrails")
print("✓ Memory Agent added as dedicated agent")
