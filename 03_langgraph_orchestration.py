# Databricks notebook source
# MAGIC %md
# MAGIC # LangGraph Orchestration

# COMMAND ----------

from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
import operator
import config

# Import agents from previous notebook
%run ./02_agents

# COMMAND ----------

# MAGIC %md
# MAGIC ## State Definition

# COMMAND ----------

class AgentState(TypedDict):
    """State passed between agents in the graph"""
    session_id: str
    query: str
    memory_agent: object
    intent: dict
    sql_result: dict
    rag_result: dict
    chart_result: dict
    narrative: str
    final_response: str
    error: str

# COMMAND ----------

# MAGIC %md
# MAGIC ## Node Functions

# COMMAND ----------

def memory_node(state: AgentState) -> AgentState:
    """Memory Agent initialization and user message storage"""
    memory_agent = MemoryAgent(state["session_id"])
    memory_agent.store_message("user", state["query"])
    
    state["memory_agent"] = memory_agent
    return state

def intent_node(state: AgentState) -> AgentState:
    """Intent analysis node"""
    memory_agent = state["memory_agent"]
    agent = IntentAgent(llm, memory_agent)
    
    intent = agent.analyze(state["query"])
    
    state["intent"] = intent
    return state

def sql_node(state: AgentState) -> AgentState:
    """Text-to-SQL execution node"""
    memory_agent = state["memory_agent"]
    agent = TextToSQLAgent(llm, memory_agent)
    
    result = agent.execute_with_retry(state["query"])
    state["sql_result"] = result
    
    if not result["success"]:
        state["error"] = result.get("error", "SQL execution failed")
    
    return state

def rag_node(state: AgentState) -> AgentState:
    """RAG retrieval and generation node"""
    memory_agent = state["memory_agent"]
    agent = RAGAgent(llm, memory_agent)
    
    result = agent.generate_answer(state["query"])
    state["rag_result"] = result
    
    if not result["success"]:
        state["error"] = result.get("answer", "RAG failed")
    
    return state

def chart_node(state: AgentState) -> AgentState:
    """Chart generation node"""
    memory_agent = state["memory_agent"]
    agent = ChartAgent(llm, memory_agent)
    
    # Only generate chart if SQL result exists
    if state.get("sql_result", {}).get("success"):
        data = state["sql_result"]["data"]
        result = agent.generate_chart(data, state["query"])
        state["chart_result"] = result
    
    return state

def narrative_node(state: AgentState) -> AgentState:
    """Narrative generation node"""
    memory_agent = state["memory_agent"]
    agent = NarrativeAgent(llm, memory_agent)
    
    # Determine result type and generate narrative
    if state.get("sql_result", {}).get("success"):
        narrative = agent.generate_narrative(state["query"], state["sql_result"], "structured")
    elif state.get("rag_result", {}).get("success"):
        narrative = agent.generate_narrative(state["query"], state["rag_result"], "unstructured")
    else:
        narrative = "I apologize, but I couldn't process your request. " + state.get("error", "")
    
    state["narrative"] = narrative
    state["final_response"] = narrative
    
    return state

# COMMAND ----------

# MAGIC %md
# MAGIC ## Routing Logic

# COMMAND ----------

def route_after_intent(state: AgentState) -> str:
    """Route based on intent analysis"""
    routing = state["intent"].get("routing", "none")
    
    if routing == "text_to_sql":
        return "sql"
    elif routing == "rag":
        return "rag"
    elif routing == "both":
        return "sql"  # Handle SQL first, then RAG if needed
    else:
        return "narrative"  # Direct to narrative for greetings/clarifications

def route_after_sql(state: AgentState) -> str:
    """Route after SQL execution"""
    if state.get("intent", {}).get("requires_chart"):
        return "chart"
    else:
        return "narrative"

def route_after_chart(state: AgentState) -> str:
    """Always go to narrative after chart"""
    return "narrative"

def route_after_rag(state: AgentState) -> str:
    """Always go to narrative after RAG"""
    return "narrative"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build LangGraph

# COMMAND ----------

def create_agent_graph():
    """Create the LangGraph workflow"""
    
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("memory", memory_node)
    workflow.add_node("intent", intent_node)
    workflow.add_node("sql", sql_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("chart", chart_node)
    workflow.add_node("narrative", narrative_node)
    
    # Set entry point - Memory Agent first
    workflow.set_entry_point("memory")
    
    # Memory Agent always routes to Intent Agent
    workflow.add_edge("memory", "intent")
    
    # Add conditional edges from intent
    workflow.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "sql": "sql",
            "rag": "rag",
            "narrative": "narrative"
        }
    )
    
    # Add conditional edges from sql
    workflow.add_conditional_edges(
        "sql",
        route_after_sql,
        {
            "chart": "chart",
            "narrative": "narrative"
        }
    )
    
    # Add edges from chart and rag to narrative
    workflow.add_edge("chart", "narrative")
    workflow.add_edge("rag", "narrative")
    
    # Narrative is the end
    workflow.add_edge("narrative", END)
    
    # Compile graph
    app = workflow.compile()
    
    return app

# Create the graph
agent_graph = create_agent_graph()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execute Query

# COMMAND ----------

def execute_query(query: str, session_id: str = "default") -> dict:
    """Execute a query through the agent graph"""
    
    initial_state = {
        "session_id": session_id,
        "query": query,
        "memory_agent": None,
        "intent": {},
        "sql_result": {},
        "rag_result": {},
        "chart_result": {},
        "narrative": "",
        "final_response": "",
        "error": ""
    }
    
    # Run the graph
    final_state = agent_graph.invoke(initial_state)
    
    return final_state

# COMMAND ----------

# Test the system
test_query = "What were the total sales last quarter?"
result = execute_query(test_query, session_id="test_session_1")

print("Query:", test_query)
print("\nIntent:", result["intent"])
print("\nFinal Response:", result["final_response"])

if result.get("sql_result", {}).get("success"):
    print("\nSQL:", result["sql_result"]["sql"])
    print("Rows returned:", result["sql_result"]["row_count"])

if result.get("chart_result", {}).get("success"):
    print("\nChart Config:", result["chart_result"]["config"])

# COMMAND ----------

print("✓ LangGraph orchestration ready")
