"""
CNN model architecture for sentiment analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class CNNSentimentClassifier(nn.Module):
    """
    Convolutional Neural Network for sentiment classification.
    Uses multiple filter sizes for n-gram feature extraction.
    """
    
    def __init__(self, vocab_size: int, embed_dim: int, output_dim: int, 
                 filter_sizes: List[int] = [3, 4, 5], num_filters: int = 100, 
                 dropout: float = 0.3):
        super(CNNSentimentClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters
        self.dropout_rate = dropout
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Convolutional layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=size) 
            for size in filter_sizes
        ])
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(len(filter_sizes) * num_filters, output_dim)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights."""
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(conv.bias, 0)
            
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)
        
        # Initialize embeddings
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass of the CNN model.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len]
            lengths: Sequence lengths (not used in CNN but kept for compatibility)
            
        Returns:
            Output logits of shape [batch_size, output_dim]
        """
        # Embedding: [batch_size, seq_len] -> [batch_size, seq_len, embed_dim]
        embedded = self.embedding(x)
        
        # Transpose for Conv1d: [batch_size, embed_dim, seq_len]
        embedded = embedded.transpose(1, 2)
        
        # Apply convolutions and max pooling
        conv_outputs = []
        for conv in self.convs:
            # Convolution + ReLU: [batch_size, num_filters, conv_seq_len]
            conv_out = torch.relu(conv(embedded))
            
            # Global max pooling: [batch_size, num_filters]
            pooled = torch.max(conv_out, dim=2)[0]
            conv_outputs.append(pooled)
        
        # Concatenate all filter outputs: [batch_size, len(filter_sizes) * num_filters]
        concatenated = torch.cat(conv_outputs, dim=1)
        
        # Apply dropout
        concatenated = self.dropout(concatenated)
        
        # Final classification: [batch_size, output_dim]
        output = self.fc(concatenated)
        
        return output
    
    def get_model_info(self) -> dict:
        """Get model configuration info."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'output_dim': self.output_dim,
            'filter_sizes': self.filter_sizes,
            'num_filters': self.num_filters,
            'dropout_rate': self.dropout_rate,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }
    
    def __str__(self) -> str:
        info = self.get_model_info()
        return f"CNNSentimentClassifier(vocab={info['vocab_size']}, params={info['trainable_parameters']:,})"

if __name__ == "__main__":
    # Test model creation
    model = CNNSentimentClassifier(
        vocab_size=1000,
        embed_dim=128,
        output_dim=3,
        filter_sizes=[3, 4, 5],
        num_filters=100,
        dropout=0.3
    )
    
    print(f"Model created: {model}")
    print(f"Model info: {model.get_model_info()}")
    
    # Test forward pass
    batch_size, seq_len = 32, 50
    dummy_input = torch.randint(0, 1000, (batch_size, seq_len))
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
    
    print("✅ Model test successful!")
