"""
CNN model trainer with PyTorch for sentiment analysis - Enhanced for small datasets.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import logging
import json
import os
from datetime import datetime
import pickle

from .cnn_model import CNNSentimentClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TrainConfig:
    """Training configuration parameters."""
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 20
    patience: int = 5
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42
    device: str = 'auto'
    save_best_model: bool = True
    
    def __post_init__(self):
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class ModelConfig:
    """Model architecture configuration."""
    embed_dim: int = 128
    filter_sizes: List[int] = None
    num_filters: int = 100
    dropout: float = 0.3
    output_dim: int = 3
    
    def __post_init__(self):
        if self.filter_sizes is None:
            self.filter_sizes = [3, 4, 5]

class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis."""
    
    def __init__(self, texts: np.ndarray, labels: np.ndarray, vocab, max_length: int):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        self.label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoded = self.vocab.encode(text)
        
        return {
            'text': torch.tensor(encoded, dtype=torch.long),
            'label': torch.tensor(self.label_map[label], dtype=torch.long),
            'length': torch.tensor(len(text.split()), dtype=torch.long)
        }

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for DataLoader."""
    texts = torch.stack([item['text'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    lengths = torch.stack([item['length'] for item in batch])
    
    return {'texts': texts, 'labels': labels, 'lengths': lengths}

class ModelTrainer:
    """CNN model trainer optimized for small datasets."""
    
    def __init__(self, train_config: TrainConfig = None, model_config: ModelConfig = None):
        self.train_config = train_config or TrainConfig()
        self.model_config = model_config or ModelConfig()
        self.device = torch.device(self.train_config.device)
        
        self.model = None
        self.vocab = None
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        
        logger.info(f"Trainer initialized with device: {self.device}")
        
    def prepare_data(self, X: np.ndarray, y: np.ndarray, vocab) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Prepare data splits optimized for small datasets."""
        logger.info("Preparing data splits for small dataset...")
        
        # Check dataset size and class distribution
        unique_labels, label_counts = np.unique(y, return_counts=True)
        total_samples = len(X)
        min_class_size = min(label_counts)
        
        logger.info(f"Total samples: {total_samples}")
        logger.info(f"Class distribution: {dict(zip(unique_labels, label_counts))}")
        logger.info(f"Minimum class size: {min_class_size}")
        
        # For small datasets, use simple splitting without stratification
        if total_samples < 15 or min_class_size < 3:
            logger.warning("Small dataset detected. Using simple random splits.")
            
            # Simple train/val/test split
            indices = np.random.RandomState(self.train_config.random_state).permutation(total_samples)
            
            # Calculate split points (ensure at least 1 sample per split)
            test_size = max(1, int(total_samples * 0.2))
            val_size = max(1, int(total_samples * 0.2)) 
            train_size = total_samples - test_size - val_size
            
            if train_size < 1:
                train_size = 1
                remaining = total_samples - train_size
                val_size = max(1, remaining // 2)
                test_size = remaining - val_size
            
            # Create splits
            train_idx = indices[:train_size]
            val_idx = indices[train_size:train_size + val_size]
            test_idx = indices[train_size + val_size:]
            
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx] 
            X_test, y_test = X[test_idx], y[test_idx]
            
        else:
            # Use stratified splits for reasonable-sized datasets
            try:
                # First split
                X_train, X_temp, y_train, y_temp = train_test_split(
                    X, y, test_size=0.4, random_state=self.train_config.random_state, stratify=y
                )
                
                # Second split - check if we can stratify
                temp_unique, temp_counts = np.unique(y_temp, return_counts=True)
                if min(temp_counts) >= 2:
                    X_val, X_test, y_val, y_test = train_test_split(
                        X_temp, y_temp, test_size=0.5, 
                        random_state=self.train_config.random_state, stratify=y_temp
                    )
                else:
                    X_val, X_test, y_val, y_test = train_test_split(
                        X_temp, y_temp, test_size=0.5, random_state=self.train_config.random_state
                    )
                    
            except ValueError as e:
                logger.warning(f"Stratified split failed: {e}. Using random split.")
                X_train, X_temp, y_train, y_temp = train_test_split(
                    X, y, test_size=0.4, random_state=self.train_config.random_state
                )
                X_val, X_test, y_val, y_test = train_test_split(
                    X_temp, y_temp, test_size=0.5, random_state=self.train_config.random_state
                )
        
        logger.info(f"Final splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create datasets and loaders
        max_length = vocab.config.max_seq_length
        train_dataset = SentimentDataset(X_train, y_train, vocab, max_length)
        val_dataset = SentimentDataset(X_val, y_val, vocab, max_length)
        test_dataset = SentimentDataset(X_test, y_test, vocab, max_length)
        
        # Adjust batch size for small datasets
        batch_size = min(self.train_config.batch_size, len(train_dataset))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        
        return train_loader, val_loader, test_loader
    
    def build_model(self, vocab_size: int) -> CNNSentimentClassifier:
        """Build CNN model."""
        model = CNNSentimentClassifier(
            vocab_size=vocab_size,
            embed_dim=self.model_config.embed_dim,
            output_dim=self.model_config.output_dim,
            filter_sizes=self.model_config.filter_sizes,
            num_filters=self.model_config.num_filters,
            dropout=self.model_config.dropout
        )
        return model.to(self.device)
    
    def train_epoch(self, model, train_loader, optimizer, criterion):
        """Train for one epoch."""
        model.train()
        total_loss = 0
        total_samples = 0
        
        for batch in train_loader:
            texts = batch['texts'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item() * texts.size(0)
            total_samples += texts.size(0)
        
        return total_loss / total_samples if total_samples > 0 else 0
    
    def validate_epoch(self, model, val_loader, criterion):
        """Validate for one epoch."""
        model.eval()
        total_loss = 0
        total_samples = 0
        correct_predictions = 0
        
        with torch.no_grad():
            for batch in val_loader:
                texts = batch['texts'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(texts)
                loss = criterion(outputs, labels)
                
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == labels).sum().item()
                
                total_loss += loss.item() * texts.size(0)
                total_samples += texts.size(0)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = correct_predictions / total_samples * 100 if total_samples > 0 else 0
        
        return avg_loss, accuracy
    
    def train(self, X: np.ndarray, y: np.ndarray, vocab) -> Dict:
        """Complete training pipeline."""
        logger.info("Starting training pipeline...")
        
        self.vocab = vocab
        train_loader, val_loader, test_loader = self.prepare_data(X, y, vocab)
        
        self.model = self.build_model(len(vocab))
        logger.info(f"Model: {self.model}")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.train_config.learning_rate)
        
        patience_counter = 0
        
        for epoch in range(self.train_config.num_epochs):
            train_loss = self.train_epoch(self.model, train_loader, optimizer, criterion)
            val_loss, val_accuracy = self.validate_epoch(self.model, val_loader, criterion)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            logger.info(f'Epoch [{epoch+1}/{self.train_config.num_epochs}] - '
                       f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                patience_counter = 0
                if self.train_config.save_best_model:
                    self.save_model('best_cnn_model')
            else:
                patience_counter += 1
                if patience_counter >= self.train_config.patience:
                    logger.info(f'Early stopping at epoch {epoch+1}')
                    break
        
        if self.train_config.save_best_model:
            try:
                self.load_model('best_cnn_model')
            except:
                logger.warning("Could not load best model")
        
        test_results = self.evaluate(test_loader)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'test_results': test_results,
            'best_val_loss': self.best_val_loss
        }
    
    def evaluate(self, test_loader):
        """Evaluate model."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                texts = batch['texts'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(texts)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        if len(all_predictions) == 0:
            return {'accuracy': 0, 'f1_weighted': 0, 'f1_macro': 0, 
                   'classification_report': 'No predictions', 'confusion_matrix': np.array([]),
                   'predictions': [], 'true_labels': []}
        
        accuracy = accuracy_score(all_labels, all_predictions)
        f1_weighted = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1_macro = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
        
        label_names = ['negative', 'neutral', 'positive']
        report = classification_report(all_labels, all_predictions, target_names=label_names, zero_division=0)
        cm = confusion_matrix(all_labels, all_predictions)
        
        return {
            'accuracy': accuracy, 'f1_weighted': f1_weighted, 'f1_macro': f1_macro,
            'classification_report': report, 'confusion_matrix': cm,
            'predictions': all_predictions, 'true_labels': all_labels
        }
    
    def save_model(self, model_name: str, save_dir: str = '../models/') -> str:
        """Save model."""
        os.makedirs(save_dir, exist_ok=True)
        
        model_path = os.path.join(save_dir, f'{model_name}.pth')
        torch.save(self.model.state_dict(), model_path)
        
        vocab_path = os.path.join(save_dir, f'{model_name}_vocab.pkl')
        with open(vocab_path, 'wb') as f:
            pickle.dump(self.vocab, f)
        
        config_path = os.path.join(save_dir, f'{model_name}_config.json')
        config_data = {
            'train_config': {
                'batch_size': self.train_config.batch_size,
                'learning_rate': self.train_config.learning_rate,
                'num_epochs': self.train_config.num_epochs
            },
            'model_config': {
                'embed_dim': self.model_config.embed_dim,
                'filter_sizes': self.model_config.filter_sizes,
                'num_filters': self.model_config.num_filters,
                'dropout': self.model_config.dropout,
                'output_dim': self.model_config.output_dim
            },
            'vocab_size': len(self.vocab),
            'training_date': datetime.now().isoformat()
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
        return model_path
    
    def load_model(self, model_name: str, save_dir: str = '../models/') -> None:
        """Load model."""
        model_path = os.path.join(save_dir, f'{model_name}.pth')
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            logger.info(f"Model loaded from {model_path}")

if __name__ == "__main__":
    print("Enhanced CNN trainer module loaded successfully!")
