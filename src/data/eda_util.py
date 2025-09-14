"""
EDA utilities and visualization functions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class EDAAnalyzer:
    """Comprehensive EDA analysis for social media data."""
    
    def __init__(self):
        plt.style.use('default')
        sns.set_palette("husl")
        
    def plot_data_distributions(self, df: pd.DataFrame, comment_df: pd.DataFrame) -> None:
        """Plot initial data distributions."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Data Distribution Analysis', fontsize=16)
        
        # Platform distribution
        df['Platform'].value_counts().plot(kind='bar', ax=axes[0,0], color='skyblue')
        axes[0,0].set_title('Platform Distribution')
        axes[0,0].set_xlabel('Platform')
        axes[0,0].set_ylabel('Number of Posts')
        
        # Comment length distribution
        comment_df['comment_length'].hist(bins=30, ax=axes[0,1], color='lightcoral')
        axes[0,1].set_title('Comment Length Distribution')
        axes[0,1].set_xlabel('Number of Words')
        axes[0,1].set_ylabel('Frequency')
        
        # Language distribution
        comment_df['language'].value_counts().plot(kind='bar', ax=axes[0,2], color='lightgreen')
        axes[0,2].set_title('Language Distribution')
        axes[0,2].set_xlabel('Language')
        axes[0,2].set_ylabel('Number of Comments')
        
        # Sentiment distributions comparison
        comment_df['vader_sentiment'].value_counts().plot(kind='bar', ax=axes[1,0], color='orange')
        axes[1,0].set_title('VADER Sentiment Distribution')
        axes[1,0].set_xlabel('Sentiment')
        axes[1,0].set_ylabel('Count')
        
        comment_df['textblob_sentiment'].value_counts().plot(kind='bar', ax=axes[1,1], color='purple')
        axes[1,1].set_title('TextBlob Sentiment Distribution')
        axes[1,1].set_xlabel('Sentiment')
        axes[1,1].set_ylabel('Count')
        
        comment_df['final_sentiment'].value_counts().plot(kind='bar', ax=axes[1,2], color='red')
        axes[1,2].set_title('Final Ensemble Sentiment Distribution')
        axes[1,2].set_xlabel('Sentiment')
        axes[1,2].set_ylabel('Count')
        
        plt.tight_layout()
        plt.show()

def generate_eda_report(data: Dict) -> str:
    """Generate comprehensive EDA report."""
    comment_df = data['comment_df']
    original_df = data['original_df']
    
    report = f"""
# Social Media Sentiment Analysis - EDA Report

## Dataset Overview
- Total posts: {len(original_df)}
- Total comments extracted: {len(comment_df)}
- English comments: {len(comment_df[comment_df['language'] == 'en'])}

## Platform Distribution
{original_df['Platform'].value_counts().to_string()}

## Sentiment Distribution
{comment_df['final_sentiment'].value_counts().to_string()}

## Comment Length Statistics
- Average comment length: {comment_df['comment_length'].mean():.2f} words
- Median comment length: {comment_df['comment_length'].median():.2f} words
- Max comment length: {comment_df['comment_length'].max()} words

## Language Distribution
{comment_df['language'].value_counts().to_string()}

## Sentiment Agreement
VADER vs TextBlob agreement: {(comment_df['vader_sentiment'] == comment_df['textblob_sentiment']).mean():.2f}
"""
    
    return report

if __name__ == "__main__":
    print("EDA utilities loaded successfully!")
