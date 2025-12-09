# Databricks notebook source
# MAGIC %md
# MAGIC # Gradio UI for Agentic Chatbot

# COMMAND ----------

import gradio as gr
import pandas as pd
import uuid
import json
from datetime import datetime

# Import orchestration from previous notebook
%run ./03_langgraph_orchestration

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gradio Interface Functions

# COMMAND ----------

def chat_interface(message: str, history: list, session_id: str) -> tuple:
    """
    Main chat interface function
    Returns: (response_text, updated_history, chart_plot)
    """
    
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # Execute query through agent graph
    result = execute_query(message, session_id)
    
    # Get response
    response = result["final_response"]
    
    # Update history
    history.append((message, response))
    
    # Generate chart if available
    chart_plot = None
    if result.get("chart_result", {}).get("success"):
        chart_config = result["chart_result"]["config"]
        data = result["chart_result"]["data"]
        chart_plot = create_chart(data, chart_config)
    
    # Format metadata
    metadata = format_metadata(result)
    
    return history, chart_plot, metadata, session_id

def create_chart(data: pd.DataFrame, config: dict):
    """Create matplotlib/plotly chart from config"""
    import matplotlib.pyplot as plt
    
    chart_type = config.get("chart_type", "table")
    
    if chart_type == "table":
        return data
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_col = config.get("x_column")
    y_col = config.get("y_column")
    
    if chart_type == "bar":
        ax.bar(data[x_col], data[y_col])
    elif chart_type == "line":
        ax.plot(data[x_col], data[y_col], marker='o')
    elif chart_type == "scatter":
        ax.scatter(data[x_col], data[y_col])
    elif chart_type == "pie":
        ax.pie(data[y_col], labels=data[x_col], autopct='%1.1f%%')
    
    ax.set_title(config.get("title", "Chart"))
    if chart_type != "pie":
        ax.set_xlabel(config.get("x_label", x_col))
        ax.set_ylabel(config.get("y_label", y_col))
    
    plt.tight_layout()
    return fig

def format_metadata(result: dict) -> str:
    """Format execution metadata for display"""
    metadata = []
    
    intent = result.get("intent", {})
    metadata.append(f"**Intent**: {intent.get('intent', 'N/A')}")
    metadata.append(f"**Data Type**: {intent.get('data_type', 'N/A')}")
    metadata.append(f"**Routing**: {intent.get('routing', 'N/A')}")
    
    if result.get("sql_result", {}).get("success"):
        sql_result = result["sql_result"]
        metadata.append(f"\n**SQL Executed**:")
        metadata.append(f"```sql\n{sql_result.get('sql', 'N/A')}\n```")
        metadata.append(f"**Rows**: {sql_result.get('row_count', 0)}")
        metadata.append(f"**Attempts**: {sql_result.get('attempts', 1)}")
    
    if result.get("rag_result", {}).get("success"):
        rag_result = result["rag_result"]
        metadata.append(f"\n**RAG Sources**:")
        for source in rag_result.get("sources", [])[:3]:
            metadata.append(f"- {source}")
        metadata.append(f"**Documents Retrieved**: {rag_result.get('num_docs', 0)}")
    
    return "\n".join(metadata)

def clear_chat():
    """Clear chat history"""
    return [], None, "", str(uuid.uuid4())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Gradio App

# COMMAND ----------

def create_gradio_app():
    """Create Gradio interface"""
    
    with gr.Blocks(title="Agentic AI Chatbot", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("# 🤖 Agentic AI Chatbot")
        gr.Markdown("Ask questions about structured data (SQL) or unstructured documents (RAG)")
        
        # Session state
        session_id_state = gr.State(value=str(uuid.uuid4()))
        
        with gr.Row():
            with gr.Column(scale=2):
                # Chat interface
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=500,
                    show_label=True
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        label="Your Message",
                        placeholder="Ask me anything about your data...",
                        scale=4
                    )
                    submit_btn = gr.Button("Send", scale=1, variant="primary")
                
                clear_btn = gr.Button("Clear Chat")
            
            with gr.Column(scale=1):
                # Metadata panel
                metadata_box = gr.Markdown(label="Execution Details")
                
                # Chart display
                chart_output = gr.Plot(label="Visualization")
        
        # Event handlers
        def respond(message, history, session_id):
            return chat_interface(message, history, session_id)
        
        submit_btn.click(
            respond,
            inputs=[msg, chatbot, session_id_state],
            outputs=[chatbot, chart_output, metadata_box, session_id_state]
        ).then(
            lambda: "",
            outputs=[msg]
        )
        
        msg.submit(
            respond,
            inputs=[msg, chatbot, session_id_state],
            outputs=[chatbot, chart_output, metadata_box, session_id_state]
        ).then(
            lambda: "",
            outputs=[msg]
        )
        
        clear_btn.click(
            clear_chat,
            outputs=[chatbot, chart_output, metadata_box, session_id_state]
        )
        
        # Examples
        gr.Examples(
            examples=[
                "What were the total sales last quarter?",
                "Show me top 10 customers by revenue",
                "What is the company policy on remote work?",
                "Compare sales across regions",
                "Summarize the Q4 financial report"
            ],
            inputs=msg
        )
    
    return app

# COMMAND ----------

# Launch Gradio app
app = create_gradio_app()
app.launch(share=False, server_port=7860)

# COMMAND ----------

print("✓ Gradio UI launched on port 7860")
