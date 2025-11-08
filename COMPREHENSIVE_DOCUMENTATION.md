# 📚 Comprehensive Documentation - Custom Dashboard Generator Agent

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Technologies & Tools](#technologies--tools)
4. [Backend Documentation](#backend-documentation)
5. [Frontend Documentation](#frontend-documentation)
6. [API Endpoints](#api-endpoints)
7. [Data Flow](#data-flow)
8. [Key Features](#key-features)
9. [Setup & Installation](#setup--installation)
10. [Configuration](#configuration)
11. [Usage Guide](#usage-guide)

---

## Project Overview

### Purpose
The Custom Dashboard Generator Agent is an end-to-end AI-powered application that:
- Automatically analyzes CSV files
- Generates interactive dashboards with visualizations
- Provides conversational interface to chat with data using Google Gemini AI
- Detects KPIs and key metrics automatically
- Creates narrative summaries using AI

### Project Type
Web Application with REST API backend and Streamlit frontend

### Target Use Case
Data analysts, business users, and developers who need quick insights from CSV data without manual analysis

---

## Architecture

### System Architecture
```
┌─────────────────┐
│  Streamlit UI   │  (Frontend - Port 8501)
│   (frontend/)   │
└────────┬────────┘
         │ HTTP REST API
         │
┌────────▼────────┐
│  FastAPI Server │  (Backend - Port 8003)
│   (backend/)    │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼───┐  ┌─▼────────┐
│ Pandas│  │ Gemini AI│
│  Data │  │   API    │
│ Store │  └──────────┘
└───────┘
```

### Component Architecture
1. **Frontend Layer (Streamlit)**
   - User interface for CSV upload
   - Dashboard visualization
   - Chat interface
   - Data display components

2. **Backend Layer (FastAPI)**
   - REST API endpoints
   - Data processing and analysis
   - Gemini AI integration
   - In-memory data storage

3. **AI Layer (Google Gemini)**
   - Code generation for data queries
   - Narrative summary generation
   - Natural language understanding

4. **Data Layer**
   - Pandas DataFrames (in-memory)
   - CSV file processing
   - Data transformation and aggregation

---

## Technologies & Tools

### Backend Technologies
- **FastAPI 0.104.1**: Modern Python web framework for building APIs
- **Uvicorn 0.24.0**: ASGI server for running FastAPI
- **Pandas 2.1.3**: Data manipulation and analysis library
- **NumPy 1.26.2**: Numerical computing library
- **Python-dotenv 1.0.0**: Environment variable management
- **Google-genai >= 0.2.0**: Google Gemini AI client library
- **Python-multipart 0.0.6**: File upload handling
- **Pydantic 2.5.0**: Data validation

### Frontend Technologies
- **Streamlit 1.28.1**: Python web framework for building interactive web apps
- **Plotly 5.18.0**: Interactive visualization library
- **Pandas 2.1.3**: Data manipulation (also used in frontend)
- **Requests**: HTTP client for API communication

### AI & ML
- **Google Gemini API**: 
  - Model: `gemini-1.5-pro` (default, configurable)
  - Used for: Code generation, natural language processing, summary generation

### Development Tools
- **Python 3.8+**: Programming language
- **Virtual Environment (venv)**: Dependency isolation
- **Git**: Version control

### Data Formats
- **CSV**: Input data format
- **JSON**: API communication format
- **Pandas DataFrame**: Internal data representation

---

## Backend Documentation

### File: `backend/main.py`

#### Imports and Dependencies
```python
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import json
import os
from dotenv import load_dotenv
from google import genai
from datetime import datetime
import io
```

#### Global Variables
- `app`: FastAPI application instance
- `GEMINI_API_KEY`: Gemini API key from environment
- `GEMINI_MODEL`: Gemini model name (default: "gemini-1.5-pro")
- `gemini_client`: Gemini AI client instance
- `datasets_store`: In-memory dictionary storing uploaded datasets (Dict[str, pd.DataFrame])

#### CORS Configuration
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```
- Allows all origins for development
- Should be restricted in production

---

### Backend Functions

#### 1. `detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]`

**Purpose**: Automatically detect and categorize columns in a DataFrame

**Parameters**:
- `df`: Pandas DataFrame to analyze

**Returns**: Dictionary with keys:
  - `"numeric"`: List of numeric column names
  - `"categorical"`: List of categorical column names
  - `"datetime"`: List of datetime column names

**Logic**:
1. Iterates through all columns
2. Checks for datetime columns (native or convertible)
3. Checks for numeric columns (int64, float64)
4. Checks for categorical columns (object type with low cardinality)
5. Uses uniqueness ratio (< 0.5) to determine categorical vs high-cardinality text

**Example Output**:
```python
{
    "numeric": ["price", "quantity", "revenue"],
    "categorical": ["category", "region", "status"],
    "datetime": ["date", "timestamp"]
}
```

---

#### 2. `detect_kpis(df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]`

**Purpose**: Detect potential Key Performance Indicators from numeric columns

**Parameters**:
- `df`: Pandas DataFrame
- `numeric_cols`: List of numeric column names

**Returns**: List of KPI dictionaries, each containing:
  - `name`: Column name
  - `type`: KPI type (revenue, quantity, conversion, growth, average, total, metric)
  - `sum`: Sum of values
  - `mean`: Mean/average value
  - `min`: Minimum value
  - `max`: Maximum value
  - `count`: Count of non-null values

**KPI Keywords**:
- `revenue`: revenue, sales, income, amount, price, cost, profit
- `quantity`: quantity, qty, units, count, volume, items
- `conversion`: conversion, rate, percentage, ratio
- `growth`: growth, change, delta, increase, decrease
- `average`: average, avg, mean
- `total`: total, sum, aggregate

**Example Output**:
```python
[
    {
        "name": "sellingprice",
        "type": "revenue",
        "sum": 1234567.89,
        "mean": 2345.67,
        "min": 500.00,
        "max": 50000.00,
        "count": 1000
    }
]
```

---

#### 3. `generate_aggregates(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> Dict[str, Any]`

**Purpose**: Generate aggregate statistics for visualizations

**Parameters**:
- `df`: Pandas DataFrame
- `numeric_cols`: List of numeric column names
- `categorical_cols`: List of categorical column names

**Returns**: Dictionary containing:
  - `top_{category_col}`: Top 10 categories with counts
  - `{numeric_col}_by_{category_col}`: Aggregations (sum, mean, count) by category

**Logic**:
1. Generates top categories for each categorical column (limited to top 10)
2. Generates numeric aggregations grouped by categorical columns
3. Limits to first 5 categorical and 2 numeric columns for performance
4. For high-cardinality columns, limits to top 15 categories

**Example Output**:
```python
{
    "top_make": {
        "BMW": 150,
        "Ford": 120,
        "Toyota": 100
    },
    "sellingprice_by_make": {
        "BMW": {
            "sum": 1234567.89,
            "mean": 8230.45,
            "count": 150
        }
    }
}
```

---

### Backend API Endpoints

#### 1. `POST /analyze`

**Purpose**: Analyze uploaded CSV file and extract structure, KPIs, and aggregates

**Request**:
- **Method**: POST
- **Content-Type**: multipart/form-data
- **Body**: CSV file upload
  ```python
  file: UploadFile = File(...)
  ```

**Response**:
```python
{
    "dataset_id": "dataset_1234567890.123",
    "rows": 1000,
    "columns": ["column1", "column2", ...],
    "column_types": {
        "numeric": ["price", "quantity"],
        "categorical": ["category", "region"],
        "datetime": ["date"]
    },
    "kpis": [
        {
            "name": "price",
            "type": "revenue",
            "sum": 1234567.89,
            "mean": 2345.67,
            "min": 500.00,
            "max": 50000.00,
            "count": 1000
        }
    ],
    "aggregates": {
        "top_category": {...},
        "price_by_category": {...}
    },
    "sample_data": [
        {"column1": "value1", "column2": "value2", ...}
    ]
}
```

**Process**:
1. Reads CSV file from upload
2. Stores DataFrame in `datasets_store` with unique dataset_id
3. Detects column types
4. Detects KPIs
5. Generates aggregates
6. Converts sample data to JSON-serializable format
7. Returns analysis results

**Error Handling**:
- Raises HTTPException(400) if CSV parsing fails
- Handles file encoding issues
- Validates CSV format

---

#### 2. `POST /explain`

**Purpose**: Generate AI-powered narrative summary of the dataset

**Request**:
- **Method**: POST
- **Content-Type**: application/json
- **Body**:
  ```python
  {
      "dataset_id": "dataset_1234567890.123",
      "kpis": [...],
      "aggregates": {...}
  }
  ```

**Response**:
```python
{
    "summary": "## Dataset Overview\n\nThis dataset contains..."
}
```

**Process**:
1. Retrieves dataset from `datasets_store`
2. Limits KPIs and aggregates to avoid token limits
3. Builds structured prompt with:
   - Dataset information
   - Column types
   - Key metrics
   - Statistical summaries
   - Top categories
   - Sample data
4. Sends prompt to Gemini API
5. Returns generated summary
6. Falls back to auto-generated summary if Gemini fails

**Prompt Structure**:
- Dataset information (rows, columns)
- Column types (numeric, categorical)
- Key metrics (KPIs)
- Statistical summaries
- Category distributions
- Sample data

**Error Handling**:
- Handles missing dataset (404)
- Handles Gemini API failures (fallback summary)
- Handles empty responses
- Supports multiple response formats from Gemini API

---

#### 3. `POST /chat`

**Purpose**: Process conversational queries about the data using AI

**Request**:
- **Method**: POST
- **Content-Type**: application/json
- **Body**:
  ```python
  {
      "dataset_id": "dataset_1234567890.123",
      "query": "What is the price of BMW in 2014?",
      "column_types": {...},
      "kpis": [...],
      "aggregates": {...}
  }
  ```

**Response**:
```python
{
    "answer": "For BMW in 2014: Mean price: $25,000...",
    "chart": {
        "type": "bar",
        "config": {
            "x": "Metric",
            "y": "Value",
            "title": "Price Statistics for BMW"
        },
        "data": [
            {"Metric": "mean", "Value": 25000},
            {"Metric": "median", "Value": 24000}
        ]
    },
    "data": [...]
}
```

**Process**:
1. **Fast Path (Direct Queries)**: 
   - Handles common queries directly without AI
   - "Which product sold the most" → Direct pandas `value_counts()`
   - "Price queries" → Direct filtering and aggregation
   - Returns immediately if fast path matches

2. **AI Code Generation**:
   - Builds prompt with dataset info and column hints
   - Sends to Gemini to generate pandas code
   - Extracts code from markdown blocks
   - Cleans up f-string issues

3. **Code Execution**:
   - Validates code safety (no dangerous operations)
   - Creates safe execution context
   - Executes pandas code
   - Extracts results from multiple possible variable names

4. **Result Processing**:
   - Converts DataFrame/Series to JSON
   - Handles numpy types
   - Formats data for frontend

5. **Answer Generation**:
   - Sends execution results to Gemini for natural language answer
   - Falls back to formatted data if Gemini fails

6. **Chart Generation**:
   - Determines chart type (bar, pie, line, scatter)
   - Creates chart configuration
   - Formats data for visualization

**Fast Path Queries**:
- "Which product sold the most" / "most" queries
- Price queries with make/brand and year filters

**Code Safety**:
- Blocks: `eval`, `exec`, `__import__`, `open`, `file`, `input`, `system`, `os.`, `subprocess`
- Only allows safe pandas operations
- Validates code before execution

**Error Handling**:
- Handles missing dataset (404)
- Handles code generation failures
- Handles code execution errors
- Handles Gemini API failures
- Provides helpful error messages

---

#### 4. `GET /health`

**Purpose**: Health check endpoint

**Request**:
- **Method**: GET
- **URL**: `/health`

**Response**:
```python
{
    "status": "healthy",
    "gemini_configured": true
}
```

**Use Case**: 
- Backend availability check
- Gemini API configuration status

---

## Frontend Documentation

### File: `frontend/app.py`

#### Imports and Dependencies
```python
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
from typing import Dict, Any, Optional
import os
from dotenv import load_dotenv
```

#### Configuration
```python
st.set_page_config(
    page_title="🧩 Custom Dashboard Generator Agent",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)
```

#### Session State Variables
- `dataset_id`: Current dataset identifier
- `analysis_result`: Analysis results from backend
- `chat_history`: List of chat messages
- `summary`: AI-generated summary

#### Backend URL
```python
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8003")
```

---

### Frontend Functions

#### 1. `check_backend_health() -> bool`

**Purpose**: Check if backend server is running

**Returns**: Boolean indicating backend availability

**Process**:
1. Sends GET request to `/health` endpoint
2. Returns True if status code is 200
3. Returns False on any error

---

#### 2. `analyze_csv(file) -> Optional[Dict[str, Any]]`

**Purpose**: Send CSV file to backend for analysis

**Parameters**:
- `file`: Uploaded file object from Streamlit

**Returns**: Analysis result dictionary or None on error

**Process**:
1. Creates multipart form data with file
2. Sends POST request to `/analyze` endpoint
3. Returns JSON response
4. Handles errors and displays error messages

---

#### 3. `get_summary(dataset_id: str, kpis: list, aggregates: dict) -> Optional[str]`

**Purpose**: Get AI-generated narrative summary

**Parameters**:
- `dataset_id`: Dataset identifier
- `kpis`: List of KPI dictionaries
- `aggregates`: Dictionary of aggregates

**Returns**: Summary text or None on error

**Process**:
1. Creates payload with dataset_id, kpis, aggregates
2. Sends POST request to `/explain` endpoint
3. Returns summary text from response
4. Handles errors and displays error messages

---

#### 4. `chat_with_data(dataset_id: str, query: str, column_types: dict, kpis: list, aggregates: dict = None) -> Optional[Dict[str, Any]]`

**Purpose**: Send chat query to backend

**Parameters**:
- `dataset_id`: Dataset identifier
- `query`: User's natural language query
- `column_types`: Column type dictionary
- `kpis`: List of KPI dictionaries
- `aggregates`: Dictionary of aggregates (optional)

**Returns**: Response dictionary with answer, chart, and data

**Process**:
1. Creates payload with all parameters
2. Sends POST request to `/chat` endpoint
3. Returns JSON response
4. Handles errors and displays error messages

---

#### 5. `create_chart(chart_config: Dict[str, Any], data: list = None) -> Optional[go.Figure]`

**Purpose**: Create Plotly chart from chart configuration

**Parameters**:
- `chart_config`: Chart configuration dictionary
- `data`: Optional data list (uses chart_config data if not provided)

**Returns**: Plotly figure object or None

**Supported Chart Types**:
- `bar`: Bar chart
- `line`: Line chart
- `pie`: Pie chart
- `scatter`: Scatter plot

**Process**:
1. Extracts chart type and config from chart_config
2. Converts data to pandas DataFrame
3. Creates appropriate Plotly chart based on type
4. Configures layout (height, margins, legend)
5. Returns figure object

**Chart Configuration Structure**:
```python
{
    "type": "bar",
    "config": {
        "x": "Category",
        "y": "Value",
        "title": "Chart Title"
    },
    "data": [
        {"Category": "A", "Value": 10},
        {"Category": "B", "Value": 20}
    ]
}
```

---

### Frontend UI Components

#### 1. Sidebar
- **File Uploader**: CSV file upload
- **Analyze Button**: Triggers analysis
- **Dataset Info**: Shows loaded dataset info
- **Load New Dataset Button**: Resets state

#### 2. Main Content Areas

##### Dashboard Tab
- **AI-Generated Summary**: Expandable section with summary
- **Regenerate Button**: Regenerates summary
- **KPI Cards**: Displays top 4 KPIs as metrics
- **Visualizations**: 
  - Top categories bar chart
  - Numeric aggregation by category
  - Pie chart for categorical distribution

##### Chat with Data Tab
- **Conversation History**: Displays chat messages
- **Chat Input**: Text input for queries
- **Send Button**: Submits query
- **Example Queries**: Clickable example questions
- **Chart Display**: Shows charts for query results

##### Dataset Info Tab
- **Column Types**: JSON display of column types
- **Detected KPIs**: JSON display of KPIs
- **Sample Data**: DataFrame display of sample rows
- **Aggregates**: JSON display of aggregates

---

## API Endpoints

### Summary Table

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/analyze` | POST | Analyze CSV file | Multipart form (CSV file) | Analysis results |
| `/explain` | POST | Generate AI summary | JSON (dataset_id, kpis, aggregates) | Summary text |
| `/chat` | POST | Process chat query | JSON (dataset_id, query, column_types, kpis, aggregates) | Answer, chart, data |
| `/health` | GET | Health check | None | Status object |

### Request/Response Examples

#### POST /analyze
```bash
curl -X POST "http://localhost:8003/analyze" \
  -F "file=@data.csv"
```

#### POST /explain
```bash
curl -X POST "http://localhost:8003/explain" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "dataset_123",
    "kpis": [...],
    "aggregates": {...}
  }'
```

#### POST /chat
```bash
curl -X POST "http://localhost:8003/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "dataset_123",
    "query": "What is the price of BMW in 2014?",
    "column_types": {...},
    "kpis": [...],
    "aggregates": {...}
  }'
```

#### GET /health
```bash
curl "http://localhost:8003/health"
```

---

## Data Flow

### CSV Upload Flow
```
User Uploads CSV
    ↓
Frontend: analyze_csv()
    ↓
Backend: POST /analyze
    ↓
Read CSV → Pandas DataFrame
    ↓
detect_column_types()
    ↓
detect_kpis()
    ↓
generate_aggregates()
    ↓
Store in datasets_store
    ↓
Return analysis results
    ↓
Frontend: Store in session_state
    ↓
Display Dashboard
```

### Summary Generation Flow
```
User Views Dashboard
    ↓
Frontend: get_summary()
    ↓
Backend: POST /explain
    ↓
Retrieve dataset from store
    ↓
Build prompt with data
    ↓
Gemini API: Generate summary
    ↓
Return summary text
    ↓
Frontend: Display in expander
```

### Chat Query Flow
```
User Asks Question
    ↓
Frontend: chat_with_data()
    ↓
Backend: POST /chat
    ↓
Fast Path Check
    ├─ Match? → Direct pandas → Return results
    └─ No Match? → Continue
    ↓
Gemini API: Generate pandas code
    ↓
Extract and clean code
    ↓
Execute code safely
    ↓
Convert results to JSON
    ↓
Gemini API: Generate natural language answer
    ↓
Generate chart configuration
    ↓
Return answer, chart, data
    ↓
Frontend: Display answer and chart
```

---

## Key Features

### 1. Automatic CSV Analysis
- **Column Type Detection**: Automatically categorizes columns
- **KPI Detection**: Identifies key metrics
- **Aggregate Generation**: Creates summary statistics

### 2. AI-Powered Summaries
- **Gemini Integration**: Uses Google Gemini Pro for summaries
- **Structured Prompts**: Provides rich context to AI
- **Fallback Summaries**: Auto-generates if AI fails

### 3. Conversational Chatbot
- **Natural Language Queries**: Understands plain English
- **Code Generation**: AI generates pandas code
- **Safe Execution**: Validates and executes code safely
- **Fast Path**: Direct handling of common queries
- **Dynamic Charts**: Generates charts from query results

### 4. Interactive Visualizations
- **Plotly Charts**: Bar, line, pie, scatter charts
- **Auto-Generated**: Created from detected data patterns
- **Query-Based**: Generated from chat queries
- **Interactive**: Zoom, pan, export capabilities

### 5. Real-Time Analysis
- **In-Memory Storage**: Fast data access
- **Streaming Responses**: Real-time updates
- **Error Handling**: Graceful error recovery

---

## Setup & Installation

### Prerequisites
- Python 3.8 or higher
- Google Gemini API key
- Internet connection (for Gemini API)

### Installation Steps

1. **Clone/Navigate to Project**
   ```bash
   cd agentdashboard
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   ```

3. **Activate Virtual Environment**
   ```bash
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

4. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Create .env File**
   ```bash
   # Windows
   echo GEMINI_API_KEY=your_api_key_here > .env
   
   # macOS/Linux
   echo "GEMINI_API_KEY=your_api_key_here" > .env
   ```

6. **Get Gemini API Key**
   - Visit: https://makersuite.google.com/app/apikey
   - Create API key
   - Add to `.env` file

---

## Configuration

### Environment Variables

#### Required
- `GEMINI_API_KEY`: Google Gemini API key

#### Optional
- `GEMINI_MODEL`: Gemini model name (default: "gemini-1.5-pro")
- `BACKEND_URL`: Backend API URL (default: "http://localhost:8003")

### .env File Format
```
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-1.5-pro
BACKEND_URL=http://localhost:8003
```

### Model Options
- `gemini-1.5-pro`: Best quality (default)
- `gemini-1.5-flash`: Faster, lower cost
- `gemini-2.0-flash-exp`: Experimental

---

## Usage Guide

### Starting the Application

1. **Start Backend**
   ```bash
   # Activate venv
   venv\Scripts\activate  # Windows
   
   # Start server
   uvicorn backend.main:app --reload --host 0.0.0.0 --port 8003
   ```

2. **Start Frontend**
   ```bash
   # Activate venv (new terminal)
   venv\Scripts\activate  # Windows
   
   # Start Streamlit
   streamlit run frontend/app.py
   ```

3. **Access Application**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:8003
   - API Docs: http://localhost:8003/docs

### Using the Application

1. **Upload CSV**
   - Click sidebar
   - Select CSV file
   - Click "🔍 Analyze Dataset"

2. **View Dashboard**
   - Navigate to "Dashboard" tab
   - View AI-generated summary
   - Explore KPIs and visualizations

3. **Chat with Data**
   - Navigate to "Chat with Data" tab
   - Ask questions in natural language
   - View answers with charts

4. **Explore Dataset Info**
   - Navigate to "Dataset Info" tab
   - View column types, KPIs, sample data

### Example Queries
- "Which product sold the most?"
- "What is the price of BMW in 2014?"
- "Show me the top 5 categories"
- "What is the total revenue by region?"
- "What is the average sales per month?"

---

## Security Considerations

### Code Execution Safety
- **No eval()**: Blocks dangerous Python functions
- **Safe Context**: Restricted execution environment
- **Validation**: Code validation before execution
- **Whitelist**: Only allows safe pandas operations

### API Security
- **CORS**: Configured for development (restrict in production)
- **Environment Variables**: API keys stored in .env (not committed)
- **Input Validation**: Validates all inputs
- **Error Handling**: Doesn't expose sensitive information

### Data Security
- **In-Memory Storage**: Data stored in memory (cleared on restart)
- **No Persistence**: Data not saved to disk
- **Temporary**: Data exists only during session

---

## Performance Optimization

### Backend Optimizations
- **In-Memory Storage**: Fast data access
- **Limited Aggregates**: Limits to top N categories
- **Fast Path Queries**: Direct pandas for common queries
- **Code Caching**: Reuses generated code when possible

### Frontend Optimizations
- **Session State**: Caches analysis results
- **Lazy Loading**: Loads charts on demand
- **Streaming**: Real-time response updates

### AI Optimizations
- **Prompt Optimization**: Structured, concise prompts
- **Token Limits**: Limits data sent to AI
- **Fallback**: Direct operations when AI unavailable

---

## Error Handling

### Backend Error Handling
- **HTTP Exceptions**: Proper status codes
- **Error Logging**: Detailed error logs
- **Graceful Degradation**: Fallbacks when AI fails
- **Validation**: Input validation before processing

### Frontend Error Handling
- **User-Friendly Messages**: Clear error messages
- **Error Display**: Streamlit error components
- **Retry Options**: Regenerate buttons
- **Status Checks**: Backend health checks

### Common Errors
- **Backend Not Available**: Check if server is running
- **Gemini API Errors**: Check API key and quota
- **CSV Format Errors**: Validate CSV format
- **Memory Errors**: Large datasets may cause issues

---

## Troubleshooting

### Backend Issues
- **Port Already in Use**: Change port or stop existing server
- **Import Errors**: Check virtual environment activation
- **Gemini API Errors**: Verify API key and internet connection

### Frontend Issues
- **Backend Connection**: Check BACKEND_URL configuration
- **Chart Not Displaying**: Check Plotly installation
- **Session State Issues**: Clear browser cache

### Data Issues
- **CSV Format**: Ensure CSV has headers
- **Large Files**: May timeout, consider chunking
- **Encoding Issues**: Ensure UTF-8 encoding

---

## Deployment

### Production Considerations
1. **Environment Variables**: Use secure secret management
2. **CORS**: Restrict allowed origins
3. **Database**: Replace in-memory storage with database
4. **Error Logging**: Implement proper logging
5. **Rate Limiting**: Add API rate limiting
6. **Authentication**: Add user authentication
7. **HTTPS**: Use HTTPS for production
8. **Scaling**: Consider horizontal scaling

### Deployment Platforms
- **Streamlit Cloud**: For frontend
- **Render/Railway**: For backend
- **Docker**: Containerized deployment
- **AWS/GCP/Azure**: Cloud deployment

---

## Future Enhancements

### Potential Features
- Database persistence for datasets
- User authentication and multi-user support
- Export functionality (PDF, Excel)
- More chart types
- Custom dashboard builder
- Scheduled reports
- Data transformation tools
- Advanced filtering
- Real-time data streaming
- Multi-file analysis

---

## Conclusion

This comprehensive documentation covers all aspects of the Custom Dashboard Generator Agent project, including:
- Complete architecture overview
- All backend functions and endpoints
- All frontend components and functions
- Technologies and tools used
- Setup and configuration
- Usage guide
- Security considerations
- Troubleshooting guide

The application provides a powerful, AI-powered solution for CSV data analysis with conversational interface and automatic dashboard generation.

---

**Document Version**: 1.0
**Last Updated**: 2025
**Project**: Custom Dashboard Generator Agent
**Built for**: AgenThink Hackathon 2025

