import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class Visualizer:
    def __init__(self, df, theme='plotly'):
        self.df = df
        self.theme = theme
        
    def distribution_plot(self, column):
        """Create distribution plot (histogram + box plot)"""
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(f'Distribution of {column}', f'Box Plot of {column}'),
            vertical_spacing=0.15
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(x=self.df[column], nbinsx=30, name='Histogram', marker_color='#1E88E5'),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(x=self.df[column], name='Box Plot', marker_color='#FFC107'),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=False, template=self.theme)
        fig.update_xaxes(title_text=column, row=2, col=1)
        
        return fig
    
    def correlation_heatmap(self):
        """Create correlation heatmap"""
        numeric_df = self.df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            # Return empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="Need at least 2 numeric columns for correlation",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        corr_matrix = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmin=-1, zmax=1,
            text=corr_matrix.round(2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Correlation Heatmap",
            height=500,
            template=self.theme
        )
        
        return fig
    
    def time_series(self, date_col, value_col):
        """Create time series plot"""
        df_sorted = self.df.sort_values(date_col)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df_sorted[date_col],
            y=df_sorted[value_col],
            mode='lines+markers',
            name=value_col,
            line=dict(color='#1E88E5', width=2),
            marker=dict(size=4)
        ))
        
        fig.update_layout(
            title=f'{value_col} over Time',
            xaxis_title=date_col,
            yaxis_title=value_col,
            height=500,
            template=self.theme
        )
        
        return fig
    
    def category_plot(self, cat_col):
        """Create categorical analysis plot"""
        # Value counts
        value_counts = self.df[cat_col].value_counts().head(10)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(f'Top 10 {cat_col}', 'Distribution'),
            specs=[[{"type": "bar"}, {"type": "pie"}]]
        )
        
        # Bar chart
        fig.add_trace(
            go.Bar(
                x=value_counts.index,
                y=value_counts.values,
                marker_color='#1E88E5',
                name='Count'
            ),
            row=1, col=1
        )
        
        # Pie chart
        fig.add_trace(
            go.Pie(
                labels=value_counts.index[:5],
                values=value_counts.values[:5],
                name='Distribution'
            ),
            row=1, col=2
        )
        
        fig.update_layout(height=400, template=self.theme)
        fig.update_xaxes(tickangle=45, row=1, col=1)
        
        return fig
    
    def outlier_plot(self, column):
        """Create outlier detection plot"""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Create scatter plot
        fig = go.Figure()
        
        # Normal points
        normal = self.df[(self.df[column] >= lower_bound) & (self.df[column] <= upper_bound)]
        fig.add_trace(go.Scatter(
            x=normal.index,
            y=normal[column],
            mode='markers',
            name='Normal',
            marker=dict(color='#1E88E5', size=6)
        ))
        
        # Outliers
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        if len(outliers) > 0:
            fig.add_trace(go.Scatter(
                x=outliers.index,
                y=outliers[column],
                mode='markers',
                name='Outliers',
                marker=dict(color='red', size=8, symbol='x')
            ))
        
        # Add bounds
        fig.add_hline(y=upper_bound, line_dash="dash", line_color="orange", annotation_text="Upper Bound")
        fig.add_hline(y=lower_bound, line_dash="dash", line_color="orange", annotation_text="Lower Bound")
        
        fig.update_layout(
            title=f'Outlier Detection - {column}',
            xaxis_title='Row Index',
            yaxis_title=column,
            height=500,
            template=self.theme
        )
        
        return fig
    
    def missing_data_plot(self):
        """Create missing data visualization"""
        missing = self.df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        
        if len(missing) == 0:
            fig = go.Figure()
            fig.add_annotation(
                text="No missing data found!",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        fig = go.Figure(data=[
            go.Bar(
                x=missing.values,
                y=missing.index,
                orientation='h',
                marker_color='#FF6B6B',
                text=missing.values,
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Missing Values by Column",
            xaxis_title="Number of Missing Values",
            yaxis_title="Column",
            height=400,
            template=self.theme
        )
        
        return fig