import pandas as pd
import numpy as np
import random
import json
from datetime import datetime

# For Google Colab - use Gemini (free)
try:
    # Try to import Google's generative AI
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except:
    GEMINI_AVAILABLE = False
    print("Gemini not available, using fallback mode")

class AIInsights:
    def __init__(self, df, temperature=0.3, use_fallback=True):
        self.df = df
        self.temperature = temperature
        self.use_fallback = use_fallback
        
        # Try to configure Gemini if available
        if GEMINI_AVAILABLE:
            try:
                # You'll need to add your API key in Colab
                # genai.configure(api_key='YOUR_KEY')
                self.model = genai.GenerativeModel('gemini-pro')
                self.ai_available = True
            except:
                self.ai_available = False
        else:
            self.ai_available = False
    
    def get_data_summary(self):
        """Create a text summary of the data for AI prompts"""
        summary = {
            'rows': len(self.df),
            'columns': len(self.df.columns),
            'column_names': list(self.df.columns),
            'data_types': {col: str(dtype) for col, dtype in self.df.dtypes.items()},
            'missing_values': self.df.isnull().sum().to_dict(),
            'numeric_columns': list(self.df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(self.df.select_dtypes(include=['object', 'category']).columns),
            'basic_stats': self.df.describe(include='all').to_dict()
        }
        return summary
    
    def generate_complete_insights(self):
        """Generate AI insights about the data"""
        if self.ai_available:
            return self._generate_with_gemini()
        else:
            return self._generate_fallback()
    
    def _generate_with_gemini(self):
        """Use Google Gemini for insights"""
        try:
            summary = self.get_data_summary()
            
            prompt = f"""
            Analyze this dataset and provide insights:
            
            Dataset Summary:
            - Rows: {summary['rows']}
            - Columns: {summary['columns']}
            - Column names: {summary['column_names']}
            - Numeric columns: {summary['numeric_columns']}
            - Categorical columns: {summary['categorical_columns']}
            
            Basic statistics: {summary['basic_stats']}
            
            Provide the following in JSON format:
            1. key_findings: 3-5 important patterns
            2. data_quality: 2-3 data quality issues
            3. recommendations: 3-5 business recommendations
            4. risks: 2-3 potential risks
            
            Be specific and use actual numbers from the data.
            """
            
            response = self.model.generate_content(prompt)
            
            # Try to parse JSON from response
            try:
                insights = json.loads(response.text)
                return insights
            except:
                # If not JSON, structure it manually
                return self._generate_fallback()
                
        except Exception as e:
            print(f"Gemini error: {e}")
            return self._generate_fallback()
    
    def _generate_fallback(self):
        """Fallback insights when AI is not available"""
        df = self.df
        
        insights = {
            'key_findings': [],
            'data_quality': [],
            'recommendations': [],
            'risks': []
        }
        
        # Basic findings
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if len(numeric_cols) > 0:
            col = numeric_cols[0]
            insights['key_findings'].append(
                f"Average {col} is {df[col].mean():.2f}, ranging from {df[col].min():.2f} to {df[col].max():.2f}"
            )
        
        if len(cat_cols) > 0:
            col = cat_cols[0]
            top_cat = df[col].value_counts().index[0]
            insights['key_findings'].append(
                f"Most common {col} is '{top_cat}' with {df[col].value_counts().iloc[0]} occurrences"
            )
        
        # Data quality
        missing = df.isnull().sum()
        if missing.sum() > 0:
            for col in missing[missing > 0].index:
                insights['data_quality'].append(
                    f"Column '{col}' has {missing[col]} missing values ({missing[col]/len(df)*100:.1f}%)"
                )
        
        # Check for duplicates
        if df.duplicated().sum() > 0:
            insights['data_quality'].append(f"Found {df.duplicated().sum()} duplicate rows")
        
        # Recommendations (template-based)
        if 'sales' in df.columns or 'revenue' in df.columns:
            insights['recommendations'].append("Consider seasonal analysis to optimize inventory")
        
        if 'customer' in df.columns.lower() if any(isinstance(x, str) for x in df.columns) else False:
            insights['recommendations'].append("Segment customers by value for targeted marketing")
        
        insights['recommendations'].append("Clean missing data before further analysis")
        
        # Risks
        if len(df) > 10000:
            insights['risks'].append("Large dataset may slow down processing")
        
        if missing.sum() > len(df) * 0.1:  # More than 10% missing
            insights['risks'].append("High missing data may bias results")
        
        return insights
    
    def answer_question(self, question):
        """Answer user questions about the data"""
        df = self.df
        
        # Simple keyword-based answers (fallback)
        question_lower = question.lower()
        
        if 'average' in question_lower or 'mean' in question_lower:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = numeric_cols[0]  # Default to first numeric
                # Try to find mentioned column
                for c in numeric_cols:
                    if c.lower() in question_lower:
                        col = c
                        break
                return f"The average {col} is {df[col].mean():.2f}"
        
        elif 'total' in question_lower or 'sum' in question_lower:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = numeric_cols[0]
                for c in numeric_cols:
                    if c.lower() in question_lower:
                        col = c
                        break
                return f"The total {col} is {df[col].sum():.2f}"
        
        elif 'max' in question_lower or 'highest' in question_lower:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = numeric_cols[0]
                for c in numeric_cols:
                    if c.lower() in question_lower:
                        col = c
                        break
                return f"The maximum {col} is {df[col].max():.2f}"
        
        elif 'min' in question_lower or 'lowest' in question_lower:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col = numeric_cols[0]
                for c in numeric_cols:
                    if c.lower() in question_lower:
                        col = c
                        break
                return f"The minimum {col} is {df[col].min():.2f}"
        
        elif 'row' in question_lower or 'record' in question_lower:
            return f"The dataset has {len(df)} rows and {len(df.columns)} columns"
        
        elif 'missing' in question_lower or 'null' in question_lower:
            missing = df.isnull().sum().sum()
            return f"There are {missing} missing values in the dataset"
        
        else:
            return f"I understand you're asking about '{question}'. To give you a precise answer, could you be more specific? For example, ask about averages, totals, or specific columns like {', '.join(df.columns[:3])}"
    
    def generate_executive_report(self):
        """Generate a complete executive report"""
        insights = self.generate_complete_insights()
        
        report = {
            'executive_summary': "This dataset contains " + str(len(self.df)) + " records. " + insights['key_findings'][0] if insights['key_findings'] else "",
            'key_metrics': {
                'Total Records': len(self.df),
                'Total Columns': len(self.df.columns),
                'Missing Values': int(self.df.isnull().sum().sum()),
                'Duplicate Rows': int(self.df.duplicated().sum())
            },
            'recommendations': insights['recommendations'],
            'risks': insights['risks']
        }
        
        return report