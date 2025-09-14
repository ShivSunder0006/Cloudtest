"""
Model inference module for sentiment prediction.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import List, Dict, Union, Tuple
import pickle
import json
import os
import logging

from .cnn_model import CNNSentimentClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentPredictor:
    """CNN sentiment analysis predictor."""
    
    def __init__(self, model_path: str = None, vocab_path: str = None, config_path: str = None):
        self.model = None
        self.vocab = None
        self.config = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        
        if model_path:
            self.load_model(model_path, vocab_path, config_path)
    
    def load_model(self, model_path: str, vocab_path: str = None, config_path: str = None) -> None:
        """Load trained model and associated artifacts."""
        logger.info(f"Loading model from {model_path}")
        
        # Determine paths if not provided
        base_name = model_path.replace('.pth', '')
        if vocab_path is None:
            vocab_path = f"{base_name}_vocab.pkl"
        if config_path is None:
            config_path = f"{base_name}_config.json"
        
        # Load vocabulary
        if os.path.exists(vocab_path):
            with open(vocab_path, 'rb') as f:
                self.vocab = pickle.load(f)
            logger.info(f"Vocabulary loaded from {vocab_path}")
        else:
            raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")
        
        # Load config
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            logger.info(f"Config loaded from {config_path}")
        else:
            logger.warning(f"Config file not found: {config_path}")
            self.config = self._default_config()
        
        # Build and load model
        model_config = self.config.get('model_config', {})
        self.model = CNNSentimentClassifier(
            vocab_size=self.config.get('vocab_size', len(self.vocab)),
            embed_dim=model_config.get('embed_dim', 128),
            output_dim=model_config.get('output_dim', 3),
            filter_sizes=model_config.get('filter_sizes', [3, 4, 5]),
            num_filters=model_config.get('num_filters', 100),
            dropout=model_config.get('dropout', 0.3)
        ).to(self.device)
        
        # Load model weights
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        logger.info("Model loaded successfully!")
    
    def _default_config(self) -> Dict:
        """Default configuration if config file not found."""
        return {
            'model_config': {
                'embed_dim': 128,
                'filter_sizes': [3, 4, 5],
                'num_filters': 100,
                'dropout': 0.3,
                'output_dim': 3
            },
            'vocab_size': len(self.vocab) if self.vocab else 1000
        }
    
    def preprocess_text(self, text: str) -> torch.Tensor:
        """Preprocess single text for prediction."""
        if not self.vocab:
            raise ValueError("Vocabulary not loaded. Load model first.")
        
        # Encode text using vocabulary
        encoded = self.vocab.encode(text)
        
        # Convert to tensor and add batch dimension
        tensor = torch.tensor([encoded], dtype=torch.long).to(self.device)
        
        return tensor
    
    def predict_single(self, text: str) -> Dict[str, Union[str, float, Dict[str, float]]]:
        """Predict sentiment for a single text."""
        if not self.model:
            raise ValueError("Model not loaded. Load model first.")
        
        # Preprocess text
        input_tensor = self.preprocess_text(text)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = torch.max(probabilities, dim=1)[0].item()
        
        # Get probability distribution
        prob_dist = {
            self.label_map[i]: probabilities[0][i].item() 
            for i in range(len(self.label_map))
        }
        
        return {
            'text': text,
            'predicted_sentiment': self.label_map[predicted_class],
            'confidence': confidence,
            'probability_distribution': prob_dist
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict sentiment for multiple texts."""
        if not self.model:
            raise ValueError("Model not loaded. Load model first.")
        
        results = []
        
        # Process in batches for efficiency
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_tensors = [self.preprocess_text(text).squeeze(0) for text in batch_texts]
            
            # Stack tensors
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1)
                predicted_classes = torch.argmax(outputs, dim=1)
                confidences = torch.max(probabilities, dim=1)[0]
            
            # Process results
            for j, text in enumerate(batch_texts):
                prob_dist = {
                    self.label_map[k]: probabilities[j][k].item() 
                    for k in range(len(self.label_map))
                }
                
                results.append({
                    'text': text,
                    'predicted_sentiment': self.label_map[predicted_classes[j].item()],
                    'confidence': confidences[j].item(),
                    'probability_distribution': prob_dist
                })
        
        return results
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        if not self.model:
            return {"status": "No model loaded"}
        
        return {
            "model_type": "CNN Sentiment Classifier",
            "vocab_size": len(self.vocab) if self.vocab else None,
            "model_config": self.config.get('model_config', {}),
            "device": str(self.device),
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        }

def load_predictor(model_name: str = 'best_cnn_model', models_dir: str = '../models/') -> SentimentPredictor:
    """Convenience function to load a predictor."""
    model_path = os.path.join(models_dir, f'{model_name}.pth')
    vocab_path = os.path.join(models_dir, f'{model_name}_vocab.pkl')
    config_path = os.path.join(models_dir, f'{model_name}_config.json')
    
    predictor = SentimentPredictor()
    predictor.load_model(model_path, vocab_path, config_path)
    
    return predictor

if __name__ == "__main__":
    print("Inference module loaded successfully!")
