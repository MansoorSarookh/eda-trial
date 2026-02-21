import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import io

class DataProcessor:
    def __init__(self, df):
        self.df = df.copy()
        self.original_df = df.copy()
        
    def get_overview(self):
        """Get basic overview of the dataset"""
        overview = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'missing_percentage': (self.df.isnull().sum() / len(self.df) * 100).to_dict(),
            'duplicates': self.df.duplicated().sum()
        }
        return overview
    
    def handle_missing_values(self, strategy='drop', fill_value=None, columns=None):
        """Handle missing values in the dataset"""
        if columns is None:
            columns = self.df.columns
        
        if strategy == 'drop':
            self.df = self.df.dropna(subset=columns)
        elif strategy == 'fill_mean':
            for col in columns:
                if self.df[col].dtype in ['int64', 'float64']:
                    self.df[col] = self.df[col].fillna(self.df[col].mean())
        elif strategy == 'fill_median':
            for col in columns:
                if self.df[col].dtype in ['int64', 'float64']:
                    self.df[col] = self.df[col].fillna(self.df[col].median())
        elif strategy == 'fill_mode':
            for col in columns:
                self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown')
        elif strategy == 'fill_value' and fill_value is not None:
            self.df[columns] = self.df[columns].fillna(fill_value)
        
        return self.df
    
    def detect_outliers_iqr(self, column):
        """Detect outliers using IQR method"""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    
    def get_correlations(self, method='pearson'):
        """Get correlation matrix for numeric columns"""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            return numeric_df.corr(method=method)
        return pd.DataFrame()
    
    def get_summary_stats(self):
        """Get comprehensive summary statistics"""
        stats = {}
        
        # Numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            stats[col] = {
                'mean': self.df[col].mean(),
                'median': self.df[col].median(),
                'std': self.df[col].std(),
                'min': self.df[col].min(),
                'max': self.df[col].max(),
                'skew': self.df[col].skew(),
                'kurtosis': self.df[col].kurtosis()
            }
        
        # Categorical columns
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            stats[col] = {
                'unique_values': self.df[col].nunique(),
                'top_values': self.df[col].value_counts().head(3).to_dict(),
                'missing': self.df[col].isnull().sum()
            }
        
        return stats
    
    def export_cleaned_data(self, format='csv'):
        """Export cleaned data"""
        if format == 'csv':
            return self.df.to_csv(index=False)
        elif format == 'excel':
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                self.df.to_excel(writer, index=False, sheet_name='Cleaned Data')
            return output.getvalue()
        elif format == 'json':
            return self.df.to_json(orient='records')