"""
FastAPI Backend for Custom Dashboard Generator Agent
Handles CSV analysis, KPI detection, Gemini integration, and conversational queries
"""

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

# Load environment variables
load_dotenv()

app = FastAPI(title="Dashboard Generator Agent API", version="1.0.0")

# CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini Client (gets API key from GEMINI_API_KEY environment variable)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")  # Using Pro model for better performance

if GEMINI_API_KEY:
    try:
        # The client automatically gets the API key from GEMINI_API_KEY env variable
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print(f"[OK] Gemini client initialized with model: {GEMINI_MODEL}")
    except Exception as e:
        print(f"Warning: Could not initialize Gemini client: {e}")
        gemini_client = None
        print("Warning: Gemini features will be disabled.")
else:
    gemini_client = None
    print("Warning: GEMINI_API_KEY not found. Gemini features will be disabled.")


# In-memory storage for uploaded datasets (in production, use a proper database)
datasets_store: Dict[str, pd.DataFrame] = {}


def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Detect numeric, categorical, and datetime columns"""
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []
    
    for col in df.columns:
        # Check for datetime
        if df[col].dtype == 'datetime64[ns]' or pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
        # Try to convert to datetime
        elif df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].head(100), errors='raise')
                datetime_cols.append(col)
            except:
                # Check if numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    numeric_cols.append(col)
                except:
                    # Check cardinality for categorical
                    unique_ratio = df[col].nunique() / len(df)
                    if unique_ratio < 0.5 or df[col].nunique() < 50:
                        categorical_cols.append(col)
                    else:
                        categorical_cols.append(col)  # Default to categorical for object types
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols
    }


def detect_kpis(df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]:
    """Detect potential KPIs from numeric columns"""
    kpis = []
    
    # Common KPI keywords
    kpi_keywords = {
        'revenue': ['revenue', 'sales', 'income', 'amount', 'price', 'cost', 'profit', 'revenue'],
        'quantity': ['quantity', 'qty', 'units', 'count', 'volume', 'items'],
        'conversion': ['conversion', 'rate', 'percentage', 'ratio'],
        'growth': ['growth', 'change', 'delta', 'increase', 'decrease'],
        'average': ['average', 'avg', 'mean'],
        'total': ['total', 'sum', 'aggregate']
    }
    
    for col in numeric_cols:
        col_lower = col.lower()
        kpi_type = None
        
        # Match keywords
        for kpi_name, keywords in kpi_keywords.items():
            if any(keyword in col_lower for keyword in keywords):
                kpi_type = kpi_name
                break
        
        if not kpi_type:
            kpi_type = 'metric'
        
        # Calculate basic stats
        kpis.append({
            "name": col,
            "type": kpi_type,
            "sum": float(df[col].sum()) if df[col].dtype in ['int64', 'float64'] else None,
            "mean": float(df[col].mean()) if df[col].dtype in ['int64', 'float64'] else None,
            "min": float(df[col].min()) if df[col].dtype in ['int64', 'float64'] else None,
            "max": float(df[col].max()) if df[col].dtype in ['int64', 'float64'] else None,
            "count": int(df[col].count())
        })
    
    return kpis


def generate_aggregates(df: pd.DataFrame, numeric_cols: List[str], 
                       categorical_cols: List[str]) -> Dict[str, Any]:
    """Generate aggregate statistics"""
    aggregates = {}
    
    # Top categories - Always generate, but limit to top 10 for high cardinality
    for cat_col in categorical_cols[:5]:  # Limit to first 5 categorical columns
        try:
            # Always create top categories, but limit results
            top_categories = df[cat_col].value_counts().head(10).to_dict()
            if len(top_categories) > 0:
                aggregates[f"top_{cat_col}"] = {str(k): int(v) for k, v in top_categories.items()}
        except Exception as e:
            print(f"Error generating top categories for {cat_col}: {e}")
    
    # Numeric aggregations by category - Always generate for first columns
    if categorical_cols and numeric_cols:
        for cat_col in categorical_cols[:2]:  # Limit to 2 categorical columns
            try:
                # For high cardinality, limit to top 15 categories
                unique_count = df[cat_col].nunique()
                limit_categories = min(15, unique_count)
                
                for num_col in numeric_cols[:2]:  # Limit to 2 numeric columns
                    # Get top categories by sum, then aggregate
                    top_cats_series = df.groupby(cat_col)[num_col].sum().nlargest(limit_categories)
                    top_cats = list(top_cats_series.index)
                    grouped = df[df[cat_col].isin(top_cats)].groupby(cat_col)[num_col].agg(['sum', 'mean', 'count'])
                    grouped_dict = grouped.to_dict(orient='index')
                    
                    if len(grouped_dict) > 0:
                        aggregates[f"{num_col}_by_{cat_col}"] = {
                            str(k): {
                                "sum": float(v['sum']),
                                "mean": float(v['mean']),
                                "count": int(v['count'])
                            } for k, v in grouped_dict.items()
                        }
            except Exception as e:
                print(f"Error generating numeric aggregates for {cat_col}: {e}")
    
    return aggregates


@app.post("/analyze")
async def analyze_csv(file: UploadFile = File(...)):
    """
    Analyze uploaded CSV file and return structure, KPIs, and aggregates
    """
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Basic info
        dataset_id = f"dataset_{datetime.now().timestamp()}"
        datasets_store[dataset_id] = df
        
        # Detect column types
        column_types = detect_column_types(df)
        
        # Detect KPIs
        kpis = detect_kpis(df, column_types["numeric"])
        
        # Generate aggregates
        aggregates = generate_aggregates(
            df, 
            column_types["numeric"], 
            column_types["categorical"]
        )
        
        # Sample data for preview
        sample_data = df.head(10).to_dict('records')
        # Convert numpy types to native Python types
        for record in sample_data:
            for key, value in record.items():
                if pd.isna(value):
                    record[key] = None
                elif isinstance(value, (np.integer, np.floating)):
                    record[key] = float(value) if isinstance(value, np.floating) else int(value)
                elif isinstance(value, (pd.Timestamp, datetime)):
                    record[key] = value.isoformat()
                else:
                    record[key] = str(value)
        
        response = {
            "dataset_id": dataset_id,
            "rows": len(df),
            "columns": list(df.columns),
            "column_types": column_types,
            "kpis": kpis,
            "aggregates": aggregates,
            "sample_data": sample_data
        }
        
        return JSONResponse(content=response)
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error analyzing CSV: {str(e)}")


@app.post("/explain")
async def explain_data(request: Dict[str, Any]):
    """
    Generate narrative summary of the dataset using Gemini
    """
    if not gemini_client:
        return JSONResponse(content={
            "summary": "Gemini API key not configured. Please set GEMINI_API_KEY in .env file."
        })
    
    try:
        dataset_id = request.get("dataset_id")
        if dataset_id not in datasets_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        df = datasets_store[dataset_id]
        kpis = request.get("kpis", [])
        aggregates = request.get("aggregates", {})
        
        # Limit data size to avoid token limits
        # Truncate KPIs to top 10
        kpis_limited = kpis[:10] if len(kpis) > 10 else kpis
        
        # Limit aggregates size
        aggregates_limited = {}
        for key, value in list(aggregates.items())[:5]:  # Limit to 5 aggregate types
            if isinstance(value, dict):
                # Limit each aggregate to top 10 items
                if len(value) > 10:
                    aggregates_limited[key] = dict(list(value.items())[:10])
                else:
                    aggregates_limited[key] = value
            else:
                aggregates_limited[key] = value
        
        # Get sample data (limit to 3 rows for large datasets)
        sample_rows = min(3, len(df))
        sample_df = df.head(sample_rows)
        
        # Build prompt with limited data
        try:
            kpis_json = json.dumps(kpis_limited, indent=2, default=str)
        except:
            kpis_json = str(kpis_limited)[:1000]  # Fallback
        
        try:
            aggregates_json = json.dumps(aggregates_limited, indent=2, default=str)
        except:
            aggregates_json = str(aggregates_limited)[:1000]  # Fallback
        
        # Build a better prompt with structured information
        numeric_cols = [col for col in df.columns if df[col].dtype in ['int64', 'float64']]
        categorical_cols = [col for col in df.columns if df[col].dtype == 'object']
        
        # Get sample statistics
        sample_stats = ""
        if numeric_cols:
            sample_stats += "\nNumeric Column Statistics:\n"
            for col in numeric_cols[:5]:
                try:
                    col_desc = df[col].describe()
                    sample_stats += f"- {col}: mean={col_desc.get('mean', 0):,.2f}, min={col_desc.get('min', 0):,.2f}, max={col_desc.get('max', 0):,.2f}\n"
                except:
                    pass
        
        # Get top categories
        top_cats = ""
        if categorical_cols:
            top_cats += "\nTop Categories:\n"
            for col in categorical_cols[:3]:
                try:
                    top_vals = df[col].value_counts().head(3)
                    top_cats += f"- {col}: {', '.join([f'{k} ({v:,})' for k, v in top_vals.items()])}\n"
                except:
                    pass
        
        prompt = f"""You are an expert data analyst. Analyze this dataset and create a comprehensive, business-friendly summary.

DATASET INFORMATION:
- Total Rows: {len(df):,}
- Total Columns: {len(df.columns)}
- Column Names: {', '.join(list(df.columns))}

COLUMN TYPES:
- Numeric Columns ({len(numeric_cols)}): {', '.join(numeric_cols[:10])}
- Categorical Columns ({len(categorical_cols)}): {', '.join(categorical_cols[:10])}

KEY METRICS (KPIs):
{kpis_json[:2000] if len(kpis_json) > 2000 else kpis_json}

KEY AGGREGATES:
{aggregates_json[:2000] if len(aggregates_json) > 2000 else aggregates_json}

STATISTICAL SUMMARY:
{sample_stats}

CATEGORY DISTRIBUTIONS:
{top_cats}

SAMPLE DATA (first {sample_rows} rows):
{sample_df.to_string(max_rows=sample_rows, max_cols=10)}

TASK: Create a professional, business-friendly summary (2-4 paragraphs) that includes:
1. What this dataset represents (based on column names and data)
2. Key insights from the statistics and KPIs
3. Notable patterns or trends visible in the data
4. Potential use cases or business value

Write in clear, professional language. Use markdown formatting for better readability."""
        
        # Generate summary with error handling
        summary = None
        try:
            print(f"[INFO] Generating AI summary for dataset: {dataset_id}")
            print(f"[INFO] Prompt length: {len(prompt)} chars")
            
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            
            # Handle different response formats
            if hasattr(response, 'text'):
                summary = response.text
            elif hasattr(response, 'candidates') and len(response.candidates) > 0:
                if hasattr(response.candidates[0], 'content'):
                    if hasattr(response.candidates[0].content, 'parts'):
                        summary = ''.join([part.text for part in response.candidates[0].content.parts if hasattr(part, 'text')])
                    else:
                        summary = str(response.candidates[0].content)
                else:
                    summary = str(response.candidates[0])
            else:
                summary = str(response)
            
            if summary:
                summary = summary.strip()
                print(f"[OK] Generated summary ({len(summary)} chars)")
            else:
                raise ValueError("Empty response from Gemini")
                
        except Exception as gemini_error:
            import traceback
            error_trace = traceback.format_exc()
            print(f"[ERROR] Error generating summary: {error_trace}")
            
            # Generate a helpful fallback summary with actual data
            numeric_cols = [col for col in df.columns if df[col].dtype in ['int64', 'float64']]
            categorical_cols = [col for col in df.columns if df[col].dtype == 'object']
            
            # Calculate some basic stats
            basic_stats = []
            if numeric_cols:
                for col in numeric_cols[:3]:  # Top 3 numeric columns
                    try:
                        col_stats = df[col].describe()
                        basic_stats.append(f"- **{col}**: Mean = {col_stats.get('mean', 0):,.2f}, Min = {col_stats.get('min', 0):,.2f}, Max = {col_stats.get('max', 0):,.2f}")
                    except:
                        pass
            
            # Get top categories
            top_categories = []
            if categorical_cols:
                for col in categorical_cols[:2]:  # Top 2 categorical columns
                    try:
                        top_vals = df[col].value_counts().head(3)
                        top_categories.append(f"- **{col}**: {', '.join([f'{k} ({v:,})' for k, v in top_vals.items()])}")
                    except:
                        pass
            
            summary = f"""## Dataset Overview

This dataset contains **{len(df):,} rows** and **{len(df.columns)} columns**, providing comprehensive data for analysis.

### Columns
The dataset includes the following columns: {', '.join(list(df.columns)[:10])}{'...' if len(df.columns) > 10 else ''}

### Key Statistics
{chr(10).join(basic_stats) if basic_stats else '- Numeric data available for analysis'}

### Top Categories
{chr(10).join(top_categories) if top_categories else '- Categorical data available for grouping and analysis'}

### Key Metrics
The dataset contains {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns, making it suitable for various analytical operations including aggregations, filtering, and trend analysis.

**Note:** This is an automatically generated summary. For detailed insights and custom analysis, please use the chat interface."""
        
        return JSONResponse(content={"summary": summary})
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in /explain endpoint: {error_details}")
        raise HTTPException(status_code=500, detail=f"Error generating summary: {str(e)}")


@app.post("/chat")
async def chat_with_data(request: Dict[str, Any]):
    """
    Advanced conversational endpoint: Uses Gemini to generate and execute pandas code for accurate data analysis
    """
    if not gemini_client:
        return JSONResponse(content={
            "answer": "Gemini API key not configured. Please set GEMINI_API_KEY in .env file.",
            "chart": None
        })
    
    try:
        dataset_id = request.get("dataset_id")
        user_query = request.get("query", "")
        
        if not user_query or not user_query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        if dataset_id not in datasets_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        df = datasets_store[dataset_id]
        column_types = request.get("column_types", {})
        kpis = request.get("kpis", [])
        
        # Get sample data for context
        sample_df = df.head(5)
        sample_columns = list(df.columns)[:10]
        sample_df_limited = sample_df[sample_columns] if len(df.columns) > 10 else sample_df
        
        try:
            sample_str = sample_df_limited.to_string(max_rows=5, max_cols=10)
        except:
            sample_str = str(sample_df_limited.head(5))
        
        # STEP 1: Try direct fallback first for common queries (FAST PATH)
        query_lower = user_query.lower()
        direct_result = None
        
        # Fast path: Direct pandas operations for common queries
        if "sold the most" in query_lower or ("most" in query_lower and "which" in query_lower):
            # Find model/product column
            for col in ['model', 'product', 'item', 'name', 'make']:
                if col in [c.lower() for c in df.columns]:
                    actual_col = [c for c in df.columns if c.lower() == col][0]
                    if actual_col:
                        result_series = df[actual_col].value_counts().head(1)
                        if len(result_series) > 0:
                            top_item = result_series.index[0]
                            count = result_series.values[0]
                            direct_result = {
                                "answer": f"The {actual_col} that appears the most is '{top_item}' with {count:,} occurrences.",
                                "data": [{"Item": str(top_item), "Count": int(count)}],
                                "chart": {
                                    "type": "bar",
                                    "config": {"x": "Item", "y": "Count", "title": f"Most Common {actual_col}"},
                                    "data": [{"Item": str(top_item), "Count": int(count)}]
                                }
                            }
                            break
        
        # Fast path: Price queries
        if not direct_result and "price" in query_lower:
            make_col = None
            year_col = None
            price_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if 'make' in col_lower and not make_col:
                    make_col = col
                if 'year' in col_lower and not year_col:
                    year_col = col
                if any(w in col_lower for w in ['price', 'selling', 'cost']) and not price_col:
                    price_col = col
            
            if make_col and price_col:
                # Extract make from query (BMW, Ford, etc.)
                words = user_query.upper().split()
                make_value = None
                for word in words:
                    if len(word) > 2:
                        # Check if this word exists in make column
                        try:
                            unique_makes = df[make_col].astype(str).str.upper().unique()
                            if word in unique_makes:
                                make_value = word
                                break
                        except:
                            pass
                
                if make_value:
                    filtered = df[df[make_col].astype(str).str.upper() == make_value]
                    
                    # Filter by year if mentioned
                    if year_col and '2014' in user_query:
                        try:
                            filtered = filtered[filtered[year_col] == 2014]
                        except:
                            pass
                    
                    if len(filtered) > 0:
                        price_stats = filtered[price_col].agg(['mean', 'median', 'count', 'min', 'max'])
                        answer_text = f"For {make_value}"
                        if year_col and '2014' in user_query:
                            answer_text += " in 2014"
                        answer_text += f": Mean price: ${price_stats['mean']:,.2f}, Median: ${price_stats['median']:,.2f}, Count: {int(price_stats['count']):,}, Min: ${price_stats['min']:,.2f}, Max: ${price_stats['max']:,.2f}"
                        
                        direct_result = {
                            "answer": answer_text,
                            "data": [{"Metric": k, "Value": float(v)} for k, v in price_stats.items()],
                            "chart": {
                                "type": "bar",
                                "config": {"x": "Metric", "y": "Value", "title": f"Price Statistics for {make_value}"},
                                "data": [{"Metric": k, "Value": float(v)} for k, v in price_stats.items()]
                            }
                        }
        
        # If direct fallback worked, return immediately
        if direct_result:
            print(f"[OK] Used direct fallback for query: {user_query}")
            return JSONResponse(content=direct_result)
        
        # STEP 2: Use Gemini Pro to generate pandas code (if direct fallback didn't work)
        # Helpful column hints
        price_cols = [col for col in df.columns if any(word in col.lower() for word in ['price', 'cost', 'amount', 'selling', 'sale'])]
        make_cols = [col for col in df.columns if any(word in col.lower() for word in ['make', 'brand', 'manufacturer', 'company'])]
        year_cols = [col for col in df.columns if any(word in col.lower() for word in ['year', 'date', 'time'])]
        product_cols = [col for col in df.columns if any(word in col.lower() for word in ['product', 'item', 'model', 'name', 'title'])]
        
        code_generation_prompt = f"""Generate pandas code to answer: {user_query}

Dataset has {len(df):,} rows.
Columns: {', '.join(list(df.columns))}

Price columns: {', '.join(price_cols) if price_cols else 'None'}
Make columns: {', '.join(make_cols) if make_cols else 'None'}
Year columns: {', '.join(year_cols) if year_cols else 'None'}

Sample data:
{sample_str[:500]}

Generate simple pandas code. Use exact column names. Return ONLY code, assign to 'result', end with 'result' on its own line.

Example for "price of bmw in 2014":
filtered = df[(df['make'].str.upper() == 'BMW') & (df['year'] == 2014)]
result = filtered['sellingprice'].agg(['mean', 'median', 'count', 'min', 'max'])
result"""
        
        # Generate pandas code
        pandas_code = None
        try:
            print(f"[INFO] Generating code for query: {user_query}")
            code_response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=code_generation_prompt
            )
            
            # Handle response - check different response formats
            if hasattr(code_response, 'text'):
                pandas_code = code_response.text
            elif hasattr(code_response, 'candidates') and len(code_response.candidates) > 0:
                if hasattr(code_response.candidates[0], 'content'):
                    if hasattr(code_response.candidates[0].content, 'parts'):
                        pandas_code = ''.join([part.text for part in code_response.candidates[0].content.parts if hasattr(part, 'text')])
                    else:
                        pandas_code = str(code_response.candidates[0].content)
                else:
                    pandas_code = str(code_response.candidates[0])
            else:
                pandas_code = str(code_response)
            
            if pandas_code:
                pandas_code = pandas_code.strip()
            else:
                raise ValueError("Empty response from Gemini")
            
            print(f"[INFO] Raw Gemini response: {pandas_code[:300]}...")
            
            # Extract code from markdown if present
            if "```python" in pandas_code:
                pandas_code = pandas_code.split("```python")[1].split("```")[0].strip()
            elif "```" in pandas_code:
                # Try to extract code block
                parts = pandas_code.split("```")
                if len(parts) >= 2:
                    pandas_code = parts[1].strip()
                    if pandas_code.startswith("python"):
                        pandas_code = pandas_code[6:].strip()
            
            # Remove quotes if wrapped
            pandas_code = pandas_code.strip('"').strip("'")
            
            # Remove any leading/trailing whitespace
            pandas_code = pandas_code.strip()
            
            if not pandas_code or len(pandas_code) < 10:
                raise ValueError(f"Generated code too short or empty: {pandas_code}")
            
            print(f"[INFO] Extracted pandas code ({len(pandas_code)} chars): {pandas_code[:200]}...")
            
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            print(f"[ERROR] Error generating pandas code: {error_trace}")
            pandas_code = None
        
        # STEP 2: Execute the pandas code safely
        result_data = None
        execution_result = None
        chart_config = None
        
        if pandas_code and pandas_code.strip():
            try:
                # Validate code safety
                dangerous_keywords = ['eval', 'exec', '__import__', 'open', 'file', 'input', 'raw_input', 'system', 'os.', 'subprocess', '__builtins__']
                code_lower = pandas_code.lower()
                if any(keyword in code_lower for keyword in dangerous_keywords):
                    raise ValueError("Unsafe operation detected in generated code")
                
                # Create safe execution context
                safe_dict = {
                    "df": df.copy(),
                    "pd": pd,
                    "np": np
                }
                
                # Execute the code
                # First, clean up any f-string issues that might cause errors
                import re
                # Remove f-string prefixes that might cause format errors
                cleaned_code = pandas_code
                
                # Fix f-string issues in dictionary/Series literals
                # Pattern 1: f'key': value -> 'key': value
                cleaned_code = re.sub(r"\bf'([^']+)':", r"'\1':", cleaned_code)
                cleaned_code = re.sub(r'\bf"([^"]+)":', r'"\1":', cleaned_code)
                
                # Pattern 2: pd.Series(f'key': value) -> pd.Series({'key': value})
                # This handles the specific error case
                cleaned_code = re.sub(r"pd\.Series\(f'([^']+)':\s*([^,}]+)", r"pd.Series({'\1': \2", cleaned_code)
                cleaned_code = re.sub(r'pd\.Series\(f"([^"]+)":\s*([^,}]+)', r'pd.Series({"\\1": \2', cleaned_code)
                
                # Pattern 3: Remove f-string prefixes in dictionary contexts
                # Look for patterns like {f'key': ...} and fix them
                cleaned_code = re.sub(r"\{f'([^']+)':", r"{'\1':", cleaned_code)
                cleaned_code = re.sub(r'\{f"([^"]+)":', r'{"\1":', cleaned_code)
                
                # Final cleanup: remove any remaining problematic f-string prefixes in dict contexts
                if "pd.Series" in cleaned_code or "{" in cleaned_code:
                    # Replace f' and f" in dictionary/Series contexts
                    lines = cleaned_code.split('\n')
                    fixed_lines = []
                    for line in lines:
                        if "pd.Series" in line or ("{" in line and "f'" in line):
                            line = line.replace("f'", "'").replace('f"', '"')
                        fixed_lines.append(line)
                    cleaned_code = '\n'.join(fixed_lines)
                
                # Execute the cleaned code
                try:
                    exec(cleaned_code, {"__builtins__": {}}, safe_dict)
                except (SyntaxError, ValueError) as exec_err:
                    error_msg = str(exec_err)
                    print(f"[WARN] Code execution error: {error_msg}")
                    print(f"[WARN] Original code: {pandas_code[:300]}")
                    print(f"[WARN] Cleaned code: {cleaned_code[:300]}")
                    # Re-raise to be caught by outer exception handler
                    raise
                
                # Try to get result - check multiple possible variable names
                execution_result = None
                
                # Priority 1: Check for "result" variable
                if "result" in safe_dict:
                    execution_result = safe_dict["result"]
                
                # Priority 2: Check for common variable names used in examples
                if execution_result is None:
                    for var_name in ["filtered", "df_result", "agg_result", "grouped", "agg"]:
                        if var_name in safe_dict:
                            var_value = safe_dict[var_name]
                            # If it's a DataFrame or Series, it might be the result
                            if isinstance(var_value, (pd.DataFrame, pd.Series)):
                                execution_result = var_value
                                break
                
                # Priority 3: Extract last line as expression if it's not an assignment
                if execution_result is None:
                    code_lines = [line.strip() for line in pandas_code.strip().split('\n') if line.strip()]
                    if code_lines:
                        last_line = code_lines[-1]
                        # If last line is not an assignment and not a control structure
                        if "=" not in last_line and not last_line.startswith(('if', 'else', 'for', 'while', 'def', 'class', '#')):
                            try:
                                # Execute last line as expression
                                exec(f"execution_result = {last_line}", {"__builtins__": {}}, safe_dict)
                                execution_result = safe_dict.get("execution_result")
                            except Exception as e:
                                print(f"Could not execute last line as expression: {e}")
                
                print(f"[OK] Code executed successfully. Result type: {type(execution_result)}")
                
                # Convert result to usable format
                if execution_result is not None:
                    if isinstance(execution_result, pd.DataFrame):
                        if len(execution_result) > 0:
                            result_limited = execution_result.head(20)
                            result_data = result_limited.to_dict(orient='records')
                            # Convert numpy types
                            for record in result_data:
                                for key, value in record.items():
                                    if pd.isna(value):
                                        record[key] = None
                                    elif isinstance(value, (np.integer, np.floating)):
                                        record[key] = float(value) if isinstance(value, np.floating) else int(value)
                                    elif isinstance(value, (pd.Timestamp, datetime)):
                                        record[key] = value.isoformat()
                                    else:
                                        record[key] = str(value)
                    elif isinstance(execution_result, pd.Series):
                        # Handle Series (like aggregation results)
                        result_dict = dict(execution_result.head(50))
                        result_data = [{"Metric": str(k), "Value": float(v) if isinstance(v, (int, float, np.number)) else str(v)} 
                                      for k, v in result_dict.items()]
                    elif isinstance(execution_result, (int, float, str, bool)):
                        result_data = [{"Result": execution_result}]
                    elif isinstance(execution_result, dict):
                        result_data = [{"Key": str(k), "Value": float(v) if isinstance(v, (int, float, np.number)) else str(v)} 
                                      for k, v in execution_result.items()]
                    else:
                        result_data = [{"Result": str(execution_result)}]
                
            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                print(f"[ERROR] Error executing pandas code: {error_trace}")
                execution_result = None
                result_data = None
        
        # STEP 3: Generate natural language answer based on actual results
        answer = None
        
        if result_data and len(result_data) > 0:
            # We have results, generate answer using Gemini
            try:
                answer_prompt = f"""You are a helpful data analyst. Answer the user's question using the EXACT results from the data analysis.

USER QUESTION: {user_query}

EXECUTION RESULTS:
{json.dumps(result_data, indent=2, default=str) if result_data else "No results found"}

DATASET CONTEXT:
- Total Rows: {len(df):,}
- Columns: {', '.join(list(df.columns))}

INSTRUCTIONS:
1. Use the EXACT numbers from the execution results above
2. Be specific and precise - include actual values, counts, or amounts
3. Format numbers clearly (use commas for large numbers, currency symbols if applicable)
4. If results show mean/median/count, present all relevant statistics
5. Be concise but informative (2-3 sentences)
6. If no results found, explain why (e.g., no data matches the filters)

Provide a clear answer with exact numbers:"""
                
                if gemini_client:
                    answer_response = gemini_client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=answer_prompt
                    )
                    answer = answer_response.text if hasattr(answer_response, 'text') else str(answer_response)
            except Exception as e:
                print(f"Error generating answer with Gemini: {e}")
                # Fallback to simple answer
                pass
        
        # Fallback answer if Gemini failed or no results
        if not answer:
            if result_data and len(result_data) > 0:
                # Create answer from result data
                if isinstance(result_data[0], dict):
                    if "Metric" in result_data[0] and "Value" in result_data[0]:
                        # Series-like results
                        metrics_text = ", ".join([f"{item['Metric']}: {item['Value']}" for item in result_data[:5]])
                        answer = f"Based on the analysis of your query '{user_query}': {metrics_text}"
                    elif "Value" in result_data[0]:
                        answer = f"Based on the analysis: {result_data[0]['Value']}"
                    elif "Result" in result_data[0]:
                        answer = f"Result: {result_data[0]['Result']}"
                    else:
                        # Try to format the data nicely
                        answer = f"Found {len(result_data)} result(s) for your query. "
                        if len(result_data) <= 3:
                            answer += f"Results: {json.dumps(result_data, default=str)}"
                        else:
                            answer += f"Top results: {json.dumps(result_data[:3], default=str)}"
                else:
                    answer = f"Analysis complete. Found {len(result_data)} result(s)."
            elif pandas_code:
                # Code was generated but execution failed - try a simpler approach
                try:
                    # Fallback: try direct pandas operations for common queries
                    query_lower = user_query.lower()
                    
                    # Try to handle "which product sold the most" type queries
                    if "sold the most" in query_lower or "most" in query_lower:
                        # Find a suitable column for counting
                        for col in df.columns:
                            if col.lower() in ['model', 'product', 'item', 'name', 'make']:
                                result_series = df[col].value_counts().head(1)
                                if len(result_series) > 0:
                                    top_item = result_series.index[0]
                                    count = result_series.values[0]
                                    answer = f"The {col} that appears the most is '{top_item}' with {count:,} occurrences."
                                    result_data = [{"Item": str(top_item), "Count": int(count)}]
                                    break
                    
                    # Try to handle price queries
                    if "price" in query_lower and ("bmw" in query_lower or "make" in query_lower):
                        make_col = None
                        year_col = None
                        price_col = None
                        
                        for col in df.columns:
                            col_lower = col.lower()
                            if 'make' in col_lower and not make_col:
                                make_col = col
                            if 'year' in col_lower and not year_col:
                                year_col = col
                            if any(w in col_lower for w in ['price', 'selling', 'cost']) and not price_col:
                                price_col = col
                        
                        if make_col and price_col:
                            # Extract make from query
                            make_value = None
                            for word in user_query.split():
                                if len(word) > 2:
                                    # Try to find make in dataframe
                                    try:
                                        matches = df[make_col].astype(str).str.upper()
                                        if word.upper() in matches.values:
                                            make_value = word.upper()
                                            break
                                    except:
                                        pass
                            
                            if make_value:
                                filtered = df[df[make_col].astype(str).str.upper() == make_value]
                                if year_col and '2014' in user_query:
                                    try:
                                        filtered = filtered[filtered[year_col] == 2014]
                                    except:
                                        pass
                                
                                if len(filtered) > 0 and price_col:
                                    price_stats = filtered[price_col].agg(['mean', 'median', 'count', 'min', 'max'])
                                    answer = f"For {make_value} in 2014: Mean price: ${price_stats['mean']:,.2f}, Median: ${price_stats['median']:,.2f}, Count: {int(price_stats['count']):,}, Min: ${price_stats['min']:,.2f}, Max: ${price_stats['max']:,.2f}"
                                    result_data = [{"Metric": k, "Value": float(v)} for k, v in price_stats.items()]
                except Exception as fallback_err:
                    print(f"[WARN] Fallback also failed: {fallback_err}")
                    answer = f"I tried to analyze your query '{user_query}', but encountered an error. Please check backend logs for details."
            else:
                # No code generated - provide helpful error
                answer = f"I couldn't generate code to answer '{user_query}'. The AI model may be unavailable. Please check your Gemini API key and try again."
                print(f"[ERROR] No code generated for query: {user_query}")
        
        # STEP 4: Generate chart from actual results
        if result_data and len(result_data) > 0:
            try:
                # Determine chart type and structure
                first_item = result_data[0]
                
                if isinstance(first_item, dict):
                    keys = list(first_item.keys())
                    
                    # Check if we have key-value pairs suitable for charts
                    if len(keys) >= 2:
                        # Determine which columns to use
                        x_col = keys[0]
                        y_col = keys[1] if len(keys) > 1 else keys[0]
                        
                        # Check if y_col contains numeric data
                        y_values = [item.get(y_col) for item in result_data if y_col in item]
                        if y_values and any(isinstance(v, (int, float)) for v in y_values):
                            chart_type = "bar"
                            if len(result_data) > 10:
                                result_data_chart = result_data[:10]  # Limit for chart
                            else:
                                result_data_chart = result_data
                            
                            chart_config = {
                                "type": chart_type,
                                "config": {
                                    "x": x_col,
                                    "y": y_col,
                                    "title": f"Results for: {user_query}"
                                },
                                "data": result_data_chart
                            }
                    
                    # Special handling for Series-like results (Metric/Value pairs)
                    if "Metric" in keys and "Value" in keys:
                        chart_type = "bar"
                        chart_config = {
                            "type": chart_type,
                            "config": {
                                "x": "Metric",
                                "y": "Value",
                                "title": f"Analysis Results: {user_query}"
                            },
                            "data": result_data
                        }
                
            except Exception as e:
                print(f"Chart generation error: {e}")
        
        # Ensure answer is always set
        if not answer:
            answer = f"I couldn't process your query '{user_query}'. Please try rephrasing or check if the column names are correct. Available columns: {', '.join(list(df.columns)[:10])}"
        
        return JSONResponse(content={
            "answer": answer,
            "chart": chart_config,
            "data": result_data
        })
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[ERROR] Error in /chat endpoint: {error_trace}")
        
        # Try to return a helpful error message instead of crashing
        error_message = str(e)
        if "gemini" in error_message.lower() or "api" in error_message.lower():
            return JSONResponse(
                status_code=500,
                content={
                    "answer": f"I encountered an error processing your query: {error_message}. Please check your Gemini API key configuration.",
                    "chart": None,
                    "data": None
                }
            )
        else:
            return JSONResponse(
                status_code=500,
                content={
                    "answer": f"I encountered an error processing your query: {error_message}. Please try rephrasing your question or check the backend logs for more details.",
                    "chart": None,
                    "data": None
                }
            )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse(content={"status": "healthy", "gemini_configured": gemini_client is not None})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)

