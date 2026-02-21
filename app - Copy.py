import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import io
import base64
import json

# Import custom modules
from utils.data_processor import DataProcessor
from utils.ai_insights import AIInsights
from utils.visualizations import Visualizer

# Page configuration
st.set_page_config(
    page_title="AI-EDA: Intelligent Data Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .insight-box {
        background-color: #f0f2f6;
        border-left: 5px solid #1E88E5;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'ai_insights' not in st.session_state:
    st.session_state.ai_insights = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Header
st.markdown('<p class="main-header">🤖 AI-EDA: Your Intelligent Data Analyst</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload your data, ask questions, get insights - no coding required!</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.markdown("## **Upload Your Data**")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx', 'xls', 'json'],
        help="Upload CSV, Excel, or JSON file"
    )
    
    # Sample data option
    use_sample = st.checkbox("Use sample dataset", value=False)
    
    # Advanced options
    with st.expander("⚙️ Advanced Options"):
        max_rows = st.number_input("Max rows to analyze", min_value=100, max_value=100000, value=10000)
        ai_temperature = st.slider("AI Creativity", 0.0, 1.0, 0.3, help="Higher = more creative insights")
        chart_theme = st.selectbox("Chart Theme", ["plotly", "plotly_white", "plotly_dark", "ggplot2"])
    
    # Powered by
    st.markdown("---")
    st.markdown("**🚀 Powered by:**")
    st.markdown("- Google Gemini AI\n- Streamlit\n- Plotly")
    st.markdown("---")
    st.markdown("**📊 For Hackathon Demo**")

# Load data
if use_sample:
    # Create sample sales data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2025-12-31', freq='D')
    n_samples = min(1000, len(dates))
    
    sample_data = {
        'date': dates[:n_samples],
        'sales': np.random.normal(1000, 200, n_samples).cumsum(),
        'customers': np.random.poisson(50, n_samples),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
        'product': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'price': np.random.uniform(10, 100, n_samples),
        'rating': np.random.uniform(1, 5, n_samples),
        'returned': np.random.choice([True, False], n_samples, p=[0.05, 0.95])
    }
    st.session_state.df = pd.DataFrame(sample_data)
    st.sidebar.success("✅ Sample data loaded!")
    
elif uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            st.session_state.df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            st.session_state.df = pd.read_excel(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            st.session_state.df = pd.read_json(uploaded_file)
        
        st.sidebar.success(f"✅ Loaded {len(st.session_state.df)} rows, {len(st.session_state.df.columns)} columns")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {str(e)}")

# Main app - only show if data is loaded
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Initialize processors
    processor = DataProcessor(df)
    visualizer = Visualizer(df, theme=chart_theme)
    
    # Quick stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📊 Total Rows", f"{len(df):,}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📋 Total Columns", len(df.columns))
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        missing = df.isnull().sum().sum()
        st.metric("❓ Missing Values", f"{missing:,}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("💰 Est. Analysis Time", f"{(len(df)/1000)*2:.1f} sec")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 AI Insights", 
        "💬 Chat with Data", 
        "📊 Visualizations", 
        "📋 Data Overview",
        "📈 Auto Report"
    ])
    
    # Tab 1: AI Insights
    with tab1:
        st.markdown("## 🤖 AI-Powered Data Insights")
        
        # Generate AI insights button
        if st.button("🔮 Generate AI Insights", type="primary"):
            with st.spinner("AI is analyzing your data... This takes 10-15 seconds"):
                ai = AIInsights(df, temperature=ai_temperature)
                insights = ai.generate_complete_insights()
                st.session_state.ai_insights = insights
        
        # Display insights if available
        if st.session_state.ai_insights:
            insights = st.session_state.ai_insights
            
            # Key Findings
            st.markdown("### 📌 Key Findings")
            for finding in insights.get('key_findings', []):
                st.markdown(f"• {finding}")
            
            # Data Quality
            with st.expander("📊 Data Quality Assessment", expanded=True):
                for issue in insights.get('data_quality', []):
                    st.markdown(f"⚠️ {issue}")
            
            # Business Recommendations
            st.markdown("### 💡 Business Recommendations")
            for rec in insights.get('recommendations', []):
                st.markdown(f"✅ {rec}")
            
            # Risks
            with st.expander("⚠️ Risk Alerts"):
                for risk in insights.get('risks', []):
                    st.markdown(f"• {risk}")
    
    # Tab 2: Chat with Data
    with tab2:
        st.markdown("## 💬 Chat with Your Data")
        st.markdown("*Ask questions in plain English*")
        
        # Chat input
        user_question = st.text_input("Ask a question:", placeholder="e.g., What's the average sales by region?")
        
        if user_question:
            with st.spinner("AI is thinking..."):
                ai = AIInsights(df)
                response = ai.answer_question(user_question)
                
                # Add to chat history
                st.session_state.chat_history.append(("You", user_question))
                st.session_state.chat_history.append(("AI", response))
        
        # Display chat history
        for role, message in st.session_state.chat_history[-10:]:  # Show last 10 messages
            if role == "You":
                st.markdown(f"**🧑 You:** {message}")
            else:
                st.markdown(f"**🤖 AI:** {message}")
                st.markdown("---")
        
        # Example questions
        with st.expander("📝 Example Questions"):
            examples = [
                "Show me the distribution of sales",
                "Are there any outliers?",
                "What's correlated with sales?",
                "Summarize the data for me",
                "Which region performs best?",
                "Any patterns over time?"
            ]
            for ex in examples:
                if st.button(ex):
                    # This will trigger on next rerun
                    st.session_state['question'] = ex
    
    # Tab 3: Visualizations
    with tab3:
        st.markdown("## 📊 Interactive Visualizations")
        
        viz_type = st.selectbox(
            "Choose visualization type",
            ["Distribution Analysis", "Correlation Analysis", "Time Series", "Categorical Analysis", "Outlier Detection"]
        )
        
        if viz_type == "Distribution Analysis":
            col = st.selectbox("Select column", df.select_dtypes(include=[np.number]).columns)
            fig = visualizer.distribution_plot(col)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "Correlation Analysis":
            fig = visualizer.correlation_heatmap()
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "Time Series":
            date_cols = df.select_dtypes(include=['datetime64']).columns
            if len(date_cols) > 0:
                date_col = st.selectbox("Select date column", date_cols)
                numeric_col = st.selectbox("Select value column", df.select_dtypes(include=[np.number]).columns)
                fig = visualizer.time_series(date_col, numeric_col)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No date columns found for time series analysis")
                
        elif viz_type == "Categorical Analysis":
            cat_cols = df.select_dtypes(include=['object', 'category']).columns
            if len(cat_cols) > 0:
                cat_col = st.selectbox("Select categorical column", cat_cols)
                fig = visualizer.category_plot(cat_col)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No categorical columns found")
                
        elif viz_type == "Outlier Detection":
            col = st.selectbox("Select column for outlier detection", df.select_dtypes(include=[np.number]).columns)
            fig = visualizer.outlier_plot(col)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show outlier stats
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
            st.info(f"Found {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}% of data)")
    
    # Tab 4: Data Overview
    with tab4:
        st.markdown("## 📋 Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### First 5 Rows")
            st.dataframe(df.head())
            
        with col2:
            st.markdown("### Data Types")
            dtypes_df = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.values,
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values
            })
            st.dataframe(dtypes_df)
        
        st.markdown("### Summary Statistics")
        st.dataframe(df.describe(include='all'))
    
    # Tab 5: Auto Report
    with tab5:
        st.markdown("## 📈 AI-Generated Executive Report")
        
        if st.button("📄 Generate Complete Report", type="primary"):
            with st.spinner("AI is writing your executive report..."):
                ai = AIInsights(df)
                report = ai.generate_executive_report()
                
                # Display report
                st.markdown("### Executive Summary")
                st.markdown(report['executive_summary'])
                
                st.markdown("### Key Metrics")
                for k, v in report['key_metrics'].items():
                    st.markdown(f"• **{k}:** {v}")
                
                st.markdown("### AI Recommendations")
                for rec in report['recommendations']:
                    st.markdown(f"✅ {rec}")
                
                st.markdown("### Risk Assessment")
                for risk in report['risks']:
                    st.markdown(f"⚠️ {risk}")
                
                # Download button
                report_text = f"""
                AI-GENERATED EXECUTIVE REPORT
                Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
                
                {report['executive_summary']}
                
                KEY METRICS:
                {chr(10).join([f'- {k}: {v}' for k,v in report['key_metrics'].items()])}
                
                RECOMMENDATIONS:
                {chr(10).join([f'- {r}' for r in report['recommendations']])}
                
                RISKS:
                {chr(10).join([f'- {r}' for r in report['risks']])}
                """
                
                st.download_button(
                    "📥 Download Report (TXT)",
                    report_text,
                    file_name=f"AI_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
                )

else:
    # Welcome screen when no data
    st.markdown("""
    <div style="text-align: center; padding: 3rem;">
        <h2>👆 Start by uploading your data</h2>
        <p style="color: #666;">Upload a CSV, Excel, or JSON file to begin the AI-powered analysis</p>
        <p style="font-size: 1.2rem; margin-top: 2rem;">✨ What you'll get:</p>
        <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 1rem;">
            <div>🔍 AI Insights</div>
            <div>💬 Chat with Data</div>
            <div>📊 Visualizations</div>
            <div>📈 Auto Reports</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>"
    "Built with ❤️ for GenAI Hackathon | Powered by Google Gemini AI"
    "</p>", 
    unsafe_allow_html=True
)