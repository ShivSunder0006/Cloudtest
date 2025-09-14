"""
Advanced data processing module for social media sentiment analysis.
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import logging
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
nltk_downloads = ['stopwords', 'wordnet', 'punkt', 'vader_lexicon']
for download in nltk_downloads:
    try:
        nltk.download(download, quiet=True)
    except Exception as e:
        logger.warning(f"Failed to download {download}: {e}")

@dataclass
class ProcessingConfig:
    """Configuration for data processing."""
    min_word_freq: int = 2
    max_vocab_size: int = 10000
    max_seq_length: int = 100
    min_comment_length: int = 2
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42

class DataPreprocessor:
    """Advanced text preprocessing for social media data."""
    
    def __init__(self, config: ProcessingConfig = None):
        self.config = config or ProcessingConfig()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
    def __str__(self) -> str:
        return f"DataPreprocessor(vocab_size={self.config.max_vocab_size}, max_seq={self.config.max_seq_length})"
        
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text."""
        if pd.isna(text) or not str(text).strip():
            return ""
        
        text = str(text).lower()
        
        # Remove URLs, mentions, hashtags
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z\s.,!?]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stopwords
        tokens = text.split()
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 1]
        
        return ' '.join(tokens)
    
    def detect_language(self, text: str) -> str:
        """Detect language of text."""
        try:
            if not text or text.strip() == "":
                return 'unknown'
            return detect(text)
        except LangDetectException:
            return 'unknown'
    
    def get_vader_sentiment(self, text: str) -> Tuple[str, float]:
        """Get sentiment using VADER."""
        if not text:
            return 'neutral', 0.0
        
        scores = self.vader_analyzer.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            return 'positive', compound
        elif compound <= -0.05:
            return 'negative', compound
        else:
            return 'neutral', compound
    
    def get_textblob_sentiment(self, text: str) -> Tuple[str, float]:
        """Get sentiment using TextBlob."""
        if not text:
            return 'neutral', 0.0
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            return 'positive', polarity
        elif polarity < -0.1:
            return 'negative', polarity
        else:
            return 'neutral', polarity

class Vocabulary:
    """Vocabulary builder for text data."""
    
    def __init__(self, texts: List[str], config: ProcessingConfig = None):
        self.config = config or ProcessingConfig()
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.build_vocab(texts)
    
    def build_vocab(self, texts: List[str]) -> None:
        """Build vocabulary from texts."""
        word_freq = {}
        for text in texts:
            if text:
                for word in text.split():
                    word_freq[word] = word_freq.get(word, 0) + 1
        
        # Filter by frequency and sort
        filtered_words = {word: freq for word, freq in word_freq.items() 
                         if freq >= self.config.min_word_freq}
        
        sorted_words = sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)
        vocab_words = [word for word, freq in sorted_words[:self.config.max_vocab_size - 2]]
        
        # Create mappings
        for idx, word in enumerate(vocab_words, 2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        
        logger.info(f"Built vocabulary with {len(self.word2idx)} words")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to sequence of integers."""
        if not text:
            return [0] * self.config.max_seq_length
            
        tokens = text.split()
        encoded = [self.word2idx.get(word, 1) for word in tokens]
        
        # Pad or truncate
        if len(encoded) > self.config.max_seq_length:
            encoded = encoded[:self.config.max_seq_length]
        else:
            encoded.extend([0] * (self.config.max_seq_length - len(encoded)))
            
        return encoded
    
    def __len__(self) -> int:
        return len(self.word2idx)

def extract_comments(df: pd.DataFrame, preprocessor: DataPreprocessor) -> pd.DataFrame:
    """Extract and process all comments from dataset."""
    comment_cols = [f'Comment {i}' for i in range(1, 11)]
    existing_cols = [col for col in comment_cols if col in df.columns]
    
    comment_data = []
    
    for idx, row in df.iterrows():
        for col in existing_cols:
            comment_text = row[col]
            if pd.notna(comment_text) and str(comment_text).strip():
                original = str(comment_text)
                cleaned = preprocessor.clean_text(original)
                
                if cleaned and len(cleaned.split()) >= preprocessor.config.min_comment_length:
                    language = preprocessor.detect_language(original)
                    vader_sent, vader_score = preprocessor.get_vader_sentiment(original)
                    tb_sent, tb_score = preprocessor.get_textblob_sentiment(original)
                    
                    comment_data.append({
                        'post_id': row['Post_ID'],
                        'platform': row['Platform'],
                        'original_comment': original,
                        'cleaned_comment': cleaned,
                        'comment_length': len(original.split()),
                        'cleaned_length': len(cleaned.split()),
                        'language': language,
                        'vader_sentiment': vader_sent,
                        'vader_score': vader_score,
                        'textblob_sentiment': tb_sent,
                        'textblob_score': tb_score,
                        'original_sentiment': row.get('Sentiment_Score', 'unknown')
                    })
    
    return pd.DataFrame(comment_data)

def create_ensemble_sentiment(row: pd.Series) -> str:
    """Create ensemble sentiment from multiple methods."""
    vader_sent = row['vader_sentiment']
    textblob_sent = row['textblob_sentiment']
    
    if vader_sent == textblob_sent:
        return vader_sent
    
    # Use stronger score if disagreement
    if abs(row['vader_score']) > abs(row['textblob_score']):
        return vader_sent
    else:
        return textblob_sent

def load_and_process_data(file_path: str, config: ProcessingConfig = None) -> Dict:
    """Complete data loading and processing pipeline."""
    logger.info(f"Loading data from {file_path}")
    
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Loaded {len(df)} records")
        
        preprocessor = DataPreprocessor(config)
        
        # Extract comments
        comment_df = extract_comments(df, preprocessor)
        logger.info(f"Extracted {len(comment_df)} comments")
        
        # Filter English comments
        english_comments = comment_df[comment_df['language'] == 'en'].copy()
        logger.info(f"Filtered to {len(english_comments)} English comments")
        
        # Create ensemble sentiment
        english_comments['final_sentiment'] = english_comments.apply(create_ensemble_sentiment, axis=1)
        
        # Build vocabulary
        vocab = Vocabulary(english_comments['cleaned_comment'].tolist(), config)
        
        # Prepare final data
        X = english_comments['cleaned_comment'].values
        y = english_comments['final_sentiment'].values
        
        return {
            'X': X,
            'y': y,
            'vocab': vocab,
            'comment_df': english_comments,
            'original_df': df,
            'preprocessor': preprocessor,
            'config': config or ProcessingConfig()
        }
        
    except Exception as e:
        logger.error(f"Error processing data: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the data processing pipeline
    try:
        config = ProcessingConfig(max_vocab_size=5000, max_seq_length=50)
        data = load_and_process_data("../../data/raw/data.csv", config)
        
        print(f"✅ Data processing successful!")
        print(f"Features shape: {data['X'].shape}")
        print(f"Labels shape: {data['y'].shape}")
        print(f"Vocabulary size: {len(data['vocab'])}")
        print(f"Sentiment distribution:\n{pd.Series(data['y']).value_counts()}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
