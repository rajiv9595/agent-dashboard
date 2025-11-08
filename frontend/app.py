"""
Streamlit Frontend for Custom Dashboard Generator Agent
Provides CSV upload, auto-dashboard, and conversational chatbot interface
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
from typing import Dict, Any, Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="🧩 Custom Dashboard Generator Agent",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API URL
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8003")

# Initialize session state
if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary" not in st.session_state:
    st.session_state.summary = None


def check_backend_health():
    """Check if backend is running"""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def analyze_csv(file) -> Optional[Dict[str, Any]]:
    """Send CSV to backend for analysis"""
    try:
        files = {"file": (file.name, file.getvalue(), "text/csv")}
        response = requests.post(f"{BACKEND_URL}/analyze", files=files, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error analyzing CSV: {str(e)}")
        return None


def get_summary(dataset_id: str, kpis: list, aggregates: dict) -> Optional[str]:
    """Get narrative summary from backend"""
    try:
        payload = {
            "dataset_id": dataset_id,
            "kpis": kpis,
            "aggregates": aggregates
        }
        response = requests.post(f"{BACKEND_URL}/explain", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result.get("summary", "")
    except Exception as e:
        st.error(f"Error generating summary: {str(e)}")
        return None


def chat_with_data(dataset_id: str, query: str, column_types: dict, kpis: list, aggregates: dict = None) -> Optional[Dict[str, Any]]:
    """Send chat query to backend"""
    try:
        payload = {
            "dataset_id": dataset_id,
            "query": query,
            "column_types": column_types,
            "kpis": kpis,
            "aggregates": aggregates or {}
        }
        response = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=60)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error processing query: {str(e)}")
        return None


def create_chart(chart_config: Dict[str, Any], data: list = None):
    """Create Plotly chart from chart configuration"""
    if not chart_config:
        return None
    
    # Use data from chart_config if data parameter is not provided or empty
    chart_data = data if data and len(data) > 0 else chart_config.get("data", [])
    
    if not chart_data or len(chart_data) == 0:
        return None
    
    chart_type = chart_config.get("type")
    config = chart_config.get("config", {})
    
    try:
        # Convert data to DataFrame for easier handling
        df_chart = pd.DataFrame(chart_data)
        
        if chart_type == "bar":
            x_col = config.get("x", df_chart.columns[0])
            y_col = config.get("y", df_chart.columns[1] if len(df_chart.columns) > 1 else df_chart.columns[0])
            fig = px.bar(
                df_chart,
                x=x_col,
                y=y_col,
                title=config.get("title", "Bar Chart")
            )
        elif chart_type == "line":
            x_col = config.get("x", df_chart.columns[0])
            y_col = config.get("y", df_chart.columns[1] if len(df_chart.columns) > 1 else df_chart.columns[0])
            fig = px.line(
                df_chart,
                x=x_col,
                y=y_col,
                title=config.get("title", "Line Chart")
            )
        elif chart_type == "pie":
            # For pie charts, use names and values from config
            names_col = config.get("names", "name")
            values_col = config.get("values", "value")
            # Fallback to first two columns if config columns don't exist
            if names_col not in df_chart.columns:
                names_col = df_chart.columns[0]
            if values_col not in df_chart.columns:
                values_col = df_chart.columns[1] if len(df_chart.columns) > 1 else df_chart.columns[0]
            
            fig = px.pie(
                df_chart,
                names=names_col,
                values=values_col,
                title=config.get("title", "Pie Chart")
            )
        elif chart_type == "scatter":
            x_col = config.get("x", df_chart.columns[0])
            y_col = config.get("y", df_chart.columns[1] if len(df_chart.columns) > 1 else df_chart.columns[0])
            fig = px.scatter(
                df_chart,
                x=x_col,
                y=y_col,
                title=config.get("title", "Scatter Plot")
            )
        else:
            return None
        
        fig.update_layout(
            height=400,
            showlegend=True,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        return fig
    
    except Exception as e:
        import traceback
        st.warning(f"Could not create chart: {str(e)}")
        print(f"Chart creation error: {traceback.format_exc()}")
        return None


# Main UI
st.title("🧩 Custom Dashboard Generator Agent")
st.markdown("### Conversational Data Analyst with Auto-Dashboard Generation")

# Check backend health
if not check_backend_health():
    st.error(f"⚠️ Backend not available at {BACKEND_URL}. Please start the FastAPI server first.")
    st.info("Run: `uvicorn backend.main:app --reload`")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("📊 Upload Data")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload your CSV file to analyze"
    )
    
    if uploaded_file is not None:
        if st.button("🔍 Analyze Dataset", type="primary"):
            with st.spinner("Analyzing dataset..."):
                result = analyze_csv(uploaded_file)
                if result:
                    st.session_state.dataset_id = result["dataset_id"]
                    st.session_state.analysis_result = result
                    st.session_state.summary = None  # Reset summary
                    st.session_state.chat_history = []  # Reset chat
                    st.success("Dataset analyzed successfully!")
                    st.rerun()
    
    if st.session_state.analysis_result:
        st.markdown("---")
        st.success("✅ Dataset Loaded")
        st.caption(f"Rows: {st.session_state.analysis_result['rows']}")
        st.caption(f"Columns: {len(st.session_state.analysis_result['columns'])}")
        
        if st.button("🔄 Load New Dataset"):
            st.session_state.dataset_id = None
            st.session_state.analysis_result = None
            st.session_state.summary = None
            st.session_state.chat_history = []
            st.rerun()

# Main content
if not st.session_state.analysis_result:
    st.info("👆 Please upload a CSV file in the sidebar to get started.")
    
    # Show example
    st.markdown("### 📋 Example Queries You Can Ask:")
    st.markdown("""
    - "Which product sold the most?"
    - "What is the total revenue by region?"
    - "Show me the top 5 categories"
    - "What is the average sales per month?"
    - "Which region had the highest growth?"
    """)
else:
    analysis = st.session_state.analysis_result
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "💬 Chat with Data", "📋 Dataset Info"])
    
    with tab1:
        st.header("Auto-Generated Dashboard")
        
        # Generate summary if not already generated
        summary_col1, summary_col2 = st.columns([4, 1])
        with summary_col1:
            if st.session_state.summary is None:
                with st.spinner("🤖 Generating AI insights summary..."):
                    summary = get_summary(
                        st.session_state.dataset_id,
                        analysis["kpis"],
                        analysis["aggregates"]
                    )
                    if summary:
                        st.session_state.summary = summary
                    else:
                        st.session_state.summary = "Error generating summary. Please try again."
        
        with summary_col2:
            if st.button("🔄 Regenerate", help="Regenerate the AI summary"):
                st.session_state.summary = None
                st.rerun()
        
        # Display summary
        if st.session_state.summary:
            with st.expander("📝 AI-Generated Summary", expanded=True):
                st.markdown(st.session_state.summary)
        
        # KPI Cards
        st.subheader("📈 Key Performance Indicators")
        kpi_cols = st.columns(min(4, len(analysis["kpis"])))
        
        for idx, kpi in enumerate(analysis["kpis"][:4]):
            with kpi_cols[idx % len(kpi_cols)]:
                st.metric(
                    label=kpi["name"],
                    value=f"{kpi['sum']:,.0f}" if kpi.get("sum") is not None else "N/A",
                    delta=f"Avg: {kpi['mean']:,.2f}" if kpi.get("mean") is not None else None
                )
        
        # Charts section
        st.subheader("📊 Visualizations")
        
        categorical_cols = analysis["column_types"].get("categorical", [])
        numeric_cols = analysis["column_types"].get("numeric", [])
        
        # Always show charts if we have the right column types
        if categorical_cols and numeric_cols:
            col1, col2 = st.columns(2)
            
            with col1:
                # Chart 1: Top categories
                chart1_created = False
                for cat_col in categorical_cols[:3]:  # Try first 3 categorical columns
                    if f"top_{cat_col}" in analysis["aggregates"]:
                        top_data = analysis["aggregates"][f"top_{cat_col}"]
                        if top_data and len(top_data) > 0:
                            df_top = pd.DataFrame(list(top_data.items()), columns=["Category", "Count"])
                            fig = px.bar(df_top.head(10), x="Category", y="Count", 
                                        title=f"Top Categories: {cat_col}")
                            fig.update_layout(height=400)
                            st.plotly_chart(fig, use_container_width=True)
                            chart1_created = True
                            break
                
                # Fallback: Create chart directly from data if aggregates don't exist
                if not chart1_created and categorical_cols:
                    try:
                        # Get the dataset to create chart
                        # We'll create a simple value_counts chart
                        st.info("📊 Chart will be available after data analysis completes.")
                    except:
                        pass
            
            with col2:
                # Chart 2: Numeric aggregation by category
                chart2_created = False
                for cat_col in categorical_cols[:2]:
                    for num_col in numeric_cols[:2]:
                        key = f"{num_col}_by_{cat_col}"
                        if key in analysis["aggregates"]:
                            agg_data = analysis["aggregates"][key]
                            if agg_data and len(agg_data) > 0:
                                df_agg = pd.DataFrame([
                                    {"Category": k, "Sum": v.get("sum", 0)} 
                                    for k, v in agg_data.items()
                                ])
                                fig = px.bar(df_agg, x="Category", y="Sum",
                                            title=f"{num_col} by {cat_col}")
                                fig.update_layout(height=400)
                                st.plotly_chart(fig, use_container_width=True)
                                chart2_created = True
                                break
                    if chart2_created:
                        break
                
                if not chart2_created:
                    st.info("📊 Chart will be available after data analysis completes.")
        
        # Pie chart for categorical distribution
        if categorical_cols:
            pie_created = False
            for cat_col in categorical_cols[:3]:
                if f"top_{cat_col}" in analysis["aggregates"]:
                    top_data = analysis["aggregates"][f"top_{cat_col}"]
                    if top_data and len(top_data) > 0:
                        df_pie = pd.DataFrame(list(top_data.items()), columns=["Category", "Count"])
                        fig = px.pie(df_pie.head(10), values="Count", names="Category",
                                   title=f"Distribution: {cat_col}")
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
                        pie_created = True
                        break
            
            if not pie_created and categorical_cols and numeric_cols:
                # Create a default chart using the first available data
                try:
                    # Try to create a simple aggregation chart
                    st.info("💡 Ask questions in the 'Chat with Data' tab to generate visualizations!")
                except:
                    pass
        else:
            st.info("💡 No categorical columns detected. Visualizations require both categorical and numeric columns.")
    
    with tab2:
        st.header("💬 Chat with Your Data")
        st.markdown("Ask natural language questions about your dataset and get instant answers with visualizations!")
        
        # Chat history
        if st.session_state.chat_history:
            st.markdown("### 💬 Conversation History")
            for i, chat in enumerate(st.session_state.chat_history):
                with st.chat_message("user"):
                    st.write(chat["query"])
                
                with st.chat_message("assistant"):
                    st.write(chat["answer"])
                    
                    # Display chart if available
                    if chat.get("chart"):
                        # Use data from chart config or from separate data field
                        chart_data = chat["chart"].get("data") or chat.get("data", [])
                        chart_fig = create_chart(chat["chart"], chart_data)
                        if chart_fig:
                            st.markdown("#### 📊 Visualization")
                            st.plotly_chart(chart_fig, use_container_width=True)
                        elif chart_data:
                            # If chart creation failed but we have data, show it as a table
                            st.markdown("#### 📊 Data")
                            st.dataframe(pd.DataFrame(chart_data), use_container_width=True)
        
        # Chat input - using text_input + button instead of chat_input (can't be in tabs)
        st.markdown("---")
        col1, col2 = st.columns([4, 1])
        
        with col1:
            user_query = st.text_input(
                "Ask a question about your data...",
                key="chat_input",
                placeholder="e.g., Which product sold the most? What is the total revenue by region?",
                label_visibility="collapsed"
            )
        
        with col2:
            send_button = st.button("Send", type="primary", use_container_width=True)
        
        if send_button and user_query:
            # Add user message to history
            st.session_state.chat_history.append({
                "query": user_query,
                "answer": "",
                "chart": None,
                "data": None
            })
            
            # Get response from backend
            with st.spinner("🤔 Analyzing your question..."):
                response = chat_with_data(
                    st.session_state.dataset_id,
                    user_query,
                    analysis["column_types"],
                    analysis["kpis"],
                    analysis.get("aggregates", {})
                )
                
                if response:
                    # Update last chat entry
                    st.session_state.chat_history[-1]["answer"] = response.get("answer", "I couldn't process that query.")
                    st.session_state.chat_history[-1]["chart"] = response.get("chart")
                    st.session_state.chat_history[-1]["data"] = response.get("data")
                    
                    st.rerun()
        
        # Example queries
        st.markdown("### 💡 Try These Example Questions:")
        example_queries = [
            "Which product sold the most?",
            "What is the total revenue by region?",
            "Show me the top 5 categories",
            "What is the average sales per month?",
        ]
        
        # Display example queries as buttons in a grid
        example_cols = st.columns(2)
        for idx, query in enumerate(example_queries):
            with example_cols[idx % 2]:
                if st.button(f"💬 {query}", key=f"example_{query}", use_container_width=True):
                    # Process example query
                    with st.spinner("🤔 Analyzing your question..."):
                        response = chat_with_data(
                            st.session_state.dataset_id,
                            query,
                            analysis["column_types"],
                            analysis["kpis"],
                            analysis.get("aggregates", {})
                        )
                        
                        if response:
                            st.session_state.chat_history.append({
                                "query": query,
                                "answer": response.get("answer", ""),
                                "chart": response.get("chart"),
                                "data": response.get("data")
                            })
                            st.rerun()
    
    with tab3:
        st.header("📋 Dataset Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Column Types")
            st.json(analysis["column_types"])
        
        with col2:
            st.subheader("Detected KPIs")
            st.json(analysis["kpis"])
        
        st.subheader("Sample Data")
        sample_df = pd.DataFrame(analysis["sample_data"])
        st.dataframe(sample_df, use_container_width=True)
        
        st.subheader("Aggregates")
        st.json(analysis["aggregates"])

# Footer
st.markdown("---")
st.caption("🧩 Custom Dashboard Generator Agent | Built for AgenThink Hackathon 2025")

