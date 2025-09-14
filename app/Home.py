# pylint: disable=invalid-name
"""
Streamlit app for CNN sentiment analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="CNN Sentiment Analysis",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

def check_api_health():
    """Check if API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def predict_single_text(text: str, model_name: str = "default"):
    """Predict sentiment for single text."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json={"text": text},
            params={"model_name": model_name},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        return None

def predict_batch_texts(texts: List[str], model_name: str = "default"):
    """Predict sentiment for multiple texts."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict/batch",
            json={"texts": texts},
            params={"model_name": model_name},
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Batch prediction failed: {str(e)}")
        return None

def plot_sentiment_distribution(sentiment_counts: Dict[str, int]):
    """Plot sentiment distribution pie chart."""
    if not sentiment_counts:
        return None
        
    fig = px.pie(
        values=list(sentiment_counts.values()),
        names=list(sentiment_counts.keys()),
        title="Sentiment Distribution",
        color_discrete_map={
            'positive': '#2ecc71',
            'neutral': '#f39c12', 
            'negative': '#e74c3c'
        }
    )
    return fig

def plot_probability_bars(prob_dist: Dict[str, float]):
    """Plot probability distribution as bar chart."""
    fig = go.Figure(data=[
        go.Bar(
            x=list(prob_dist.keys()),
            y=list(prob_dist.values()),
            marker_color=['#e74c3c', '#f39c12', '#2ecc71'],
            text=[f"{v:.3f}" for v in prob_dist.values()],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Probabilities",
        xaxis_title="Sentiment",
        yaxis_title="Probability",
        showlegend=False
    )
    
    return fig

def main():
    """Main Streamlit app."""
    
    # Header
    st.title("🎭 CNN Sentiment Analysis")
    st.markdown("**Real-time sentiment analysis powered by deep learning**")
    
    # Check API status
    api_status = check_api_health()
    
    if not api_status:
        st.error("⚠️ API is not running! Please start the backend server first.")
        st.code("python app/backend.py", language="bash")
        st.info("💡 Run the command above in another terminal to start the API server.")
        st.stop()
    
    st.success("✅ API is running!")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        model_name = st.selectbox(
            "Select Model",
            ["default"],
            help="Choose the model for predictions"
        )
        
        st.markdown("---")
        st.markdown("### 📋 Features")
        st.markdown("- 🔍 Single text prediction")
        st.markdown("- 📊 Batch text analysis")
        st.markdown("- 📁 File upload (CSV/JSON)")
        st.markdown("- 📈 Interactive visualizations")
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📊 Batch Analysis", "📁 File Upload"])
    
    with tab1:
        st.header("🔍 Single Text Analysis")
        
        # Text input
        user_text = st.text_area(
            "Enter text to analyze:",
            placeholder="Type your text here... (e.g., 'I love this product!')",
            height=100
        )
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            predict_button = st.button("🎯 Predict", type="primary")
        
        if predict_button and user_text.strip():
            with st.spinner("Analyzing sentiment..."):
                result = predict_single_text(user_text, model_name)
                
                if result:
                    # Display result
                    sentiment = result['predicted_sentiment']
                    confidence = result['confidence']
                    
                    # Sentiment emoji mapping
                    emoji_map = {
                        'positive': '😊',
                        'neutral': '😐',
                        'negative': '😞'
                    }
                    
                    # Color mapping
                    color_map = {
                        'positive': '#2ecc71',
                        'neutral': '#f39c12',
                        'negative': '#e74c3c'
                    }
                    
                    st.markdown(f"""
                    <div style="background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 1rem 0;">
                        <h3>{emoji_map[sentiment]} Predicted Sentiment: <span style="color: {color_map[sentiment]}">{sentiment.title()}</span></h3>
                        <p><strong>Confidence:</strong> {confidence:.3f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Probability distribution
                    st.subheader("📊 Probability Distribution")
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        fig = plot_probability_bars(result['probability_distribution'])
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.metric("Positive", f"{result['probability_distribution']['positive']:.3f}")
                        st.metric("Neutral", f"{result['probability_distribution']['neutral']:.3f}")
                        st.metric("Negative", f"{result['probability_distribution']['negative']:.3f}")
    
    with tab2:
        st.header("📊 Batch Text Analysis")
        
        # Text input
        batch_text = st.text_area(
            "Enter multiple texts (one per line):",
            placeholder="Enter each text on a new line...\nExample line 1\nExample line 2",
            height=150
        )
        
        if batch_text.strip():
            texts_to_analyze = [line.strip() for line in batch_text.split('\n') if line.strip()]
            st.info(f"📝 Ready to analyze {len(texts_to_analyze)} texts")
            
            if st.button("🎯 Analyze All", type="primary"):
                with st.spinner(f"Analyzing {len(texts_to_analyze)} texts..."):
                    result = predict_batch_texts(texts_to_analyze, model_name)
                    
                    if result:
                        predictions = result['predictions']
                        
                        # Summary metrics
                        st.subheader("📈 Summary")
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Texts", result['total_count'])
                        
                        with col2:
                            avg_confidence = np.mean([p['confidence'] for p in predictions])
                            st.metric("Avg Confidence", f"{avg_confidence:.3f}")
                        
                        with col3:
                            positive_count = result['sentiment_summary'].get('positive', 0)
                            st.metric("Positive", positive_count)
                        
                        with col4:
                            negative_count = result['sentiment_summary'].get('negative', 0)
                            st.metric("Negative", negative_count)
                        
                        # Visualization
                        fig = plot_sentiment_distribution(result['sentiment_summary'])
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Detailed results
                        st.subheader("📋 Detailed Results")
                        
                        # Convert to DataFrame
                        df_results = pd.DataFrame([
                            {
                                'Text': p['text'][:100] + '...' if len(p['text']) > 100 else p['text'],
                                'Sentiment': p['predicted_sentiment'],
                                'Confidence': f"{p['confidence']:.3f}"
                            }
                            for p in predictions
                        ])
                        
                        st.dataframe(df_results, use_container_width=True)
                        
                        # Download results
                        csv = df_results.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="sentiment_analysis_results.csv",
                            mime="text/csv"
                        )
    
    with tab3:
        st.header("📁 File Upload Analysis")
        
        uploaded_file = st.file_uploader(
            "Upload CSV or JSON file",
            type=['csv', 'json'],
            help="Upload a file containing texts to analyze"
        )
        
        if uploaded_file:
            st.info(f"📄 File: {uploaded_file.name} ({uploaded_file.size} bytes)")
            
            text_column = st.text_input(
                "Text column name",
                value="text",
                help="Name of the column containing text data"
            )
            
            if st.button("🎯 Analyze File", type="primary"):
                with st.spinner("Processing file..."):
                    try:
                        # Prepare file upload
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                        params = {"text_column": text_column, "model_name": model_name}
                        
                        response = requests.post(
                            f"{API_BASE_URL}/analyze/file",
                            files=files,
                            params=params,
                            timeout=120
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            # File info
                            st.subheader("📄 File Information")
                            file_info = result['file_info']
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Filename", file_info['filename'])
                            with col2:
                                st.metric("Total Rows", file_info['total_rows'])
                            with col3:
                                st.metric("Text Column", file_info['text_column'])
                            
                            # Analysis results
                            st.subheader("📊 Analysis Results")
                            analysis = result['analysis']
                            
                            # Display metrics
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Total Texts", analysis['total_texts'])
                                st.metric("Average Confidence", f"{analysis['average_confidence']:.3f}")
                            
                            # Sample predictions
                            st.subheader("📋 Sample Predictions")
                            sample_df = pd.DataFrame(result['sample_predictions'])
                            st.dataframe(sample_df, use_container_width=True)
                            
                        else:
                            st.error(f"File analysis failed: {response.text}")
                    
                    except Exception as e:
                        st.error(f"Error processing file: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; padding: 1rem;">
            <p>🎭 CNN Sentiment Analysis | Built with Streamlit & FastAPI</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
