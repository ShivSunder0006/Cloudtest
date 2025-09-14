"""
Main pipeline orchestration for CNN sentiment analysis.
"""

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Dict, Optional
import json
import pickle

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

from data.processor import load_and_process_data, ProcessingConfig
from models.trainer import ModelTrainer, TrainConfig, ModelConfig
from models.inference import SentimentPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MLPipeline:
    """Complete ML pipeline for sentiment analysis."""
    
    def __init__(self, config_file: Optional[str] = None):
        self.processing_config = ProcessingConfig()
        self.train_config = TrainConfig()
        self.model_config = ModelConfig()
        
        if config_file:
            self.load_config(config_file)
    
    def load_config(self, config_file: str) -> None:
        """Load configuration from file."""
        try:
            with open(config_file, 'r') as f:
                config_data = json.load(f)
            
            # Update configurations
            if 'processing' in config_data:
                for key, value in config_data['processing'].items():
                    setattr(self.processing_config, key, value)
            
            if 'training' in config_data:
                for key, value in config_data['training'].items():
                    setattr(self.train_config, key, value)
            
            if 'model' in config_data:
                for key, value in config_data['model'].items():
                    setattr(self.model_config, key, value)
            
            logger.info(f"Configuration loaded from {config_file}")
        except Exception as e:
            logger.warning(f"Could not load config from {config_file}: {e}")
    
    def run_data_processing(self, data_path: str, save_processed: bool = True) -> Dict:
        """Run data processing pipeline."""
        logger.info("=" * 50)
        logger.info("STARTING DATA PROCESSING PIPELINE")
        logger.info("=" * 50)
        
        try:
            data = load_and_process_data(data_path, self.processing_config)
            
            logger.info(f"✅ Data processing completed successfully!")
            logger.info(f"   - Total samples: {len(data['X'])}")
            logger.info(f"   - Vocabulary size: {len(data['vocab'])}")
            
            # Show sentiment distribution
            import pandas as pd
            sentiment_counts = pd.Series(data['y']).value_counts()
            logger.info(f"   - Sentiment distribution: {dict(sentiment_counts)}")
            
            if save_processed:
                processed_dir = Path("../data/processed")
                processed_dir.mkdir(exist_ok=True)
                
                # Save processed data
                with open(processed_dir / "processed_data.pkl", 'wb') as f:
                    pickle.dump(data, f)
                logger.info(f"   - Processed data saved to ../data/processed/")
            
            return data
            
        except Exception as e:
            logger.error(f"❌ Data processing failed: {str(e)}")
            raise
    
    def run_model_training(self, data: Dict, model_name: str = "sentiment_cnn") -> Dict:
        """Run model training pipeline."""
        logger.info("=" * 50)
        logger.info("STARTING MODEL TRAINING PIPELINE")
        logger.info("=" * 50)
        
        try:
            trainer = ModelTrainer(self.train_config, self.model_config)
            results = trainer.train(data['X'], data['y'], data['vocab'])
            
            # Save model
            model_path = trainer.save_model(model_name)
            
            logger.info(f"✅ Model training completed successfully!")
            logger.info(f"   - Model saved to: {model_path}")
            logger.info(f"   - Test accuracy: {results['test_results']['accuracy']:.4f}")
            logger.info(f"   - F1-weighted: {results['test_results']['f1_weighted']:.4f}")
            logger.info(f"   - Training epochs: {len(results['train_losses'])}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Model training failed: {str(e)}")
            raise
    
    def run_inference(self, texts: list, model_name: str = "sentiment_cnn") -> list:
        """Run inference pipeline."""
        logger.info("=" * 50)
        logger.info("STARTING INFERENCE PIPELINE")
        logger.info("=" * 50)
        
        try:
            # Load predictor
            model_path = f"../models/{model_name}.pth"
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            predictor = SentimentPredictor()
            predictor.load_model(model_path)
            
            results = predictor.predict_batch(texts)
            
            logger.info(f"✅ Inference completed successfully!")
            logger.info(f"   - Processed {len(texts)} texts")
            
            # Print sample results
            for i, result in enumerate(results[:3]):
                text_preview = result['text'][:50] + "..." if len(result['text']) > 50 else result['text']
                logger.info(f"   - Sample {i+1}: '{text_preview}' -> {result['predicted_sentiment']} ({result['confidence']:.3f})")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Inference failed: {str(e)}")
            raise
    
    def run_full_pipeline(self, data_path: str, model_name: str = "sentiment_cnn") -> Dict:
        """Run complete pipeline from data to trained model."""
        logger.info("🚀 STARTING COMPLETE ML PIPELINE")
        
        # Step 1: Data Processing
        data = self.run_data_processing(data_path)
        
        # Step 2: Model Training
        training_results = self.run_model_training(data, model_name)
        
        # Step 3: Sample Inference Test
        sample_texts = [
            "I love this product! It's amazing!",
            "This is terrible, worst experience ever.",
            "It's okay, nothing special really."
        ]
        
        inference_results = self.run_inference(sample_texts, model_name)
        
        logger.info("🎉 COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
        
        return {
            'data': data,
            'training_results': training_results,
            'sample_inference': inference_results
        }

def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(description='CNN Sentiment Analysis Pipeline')
    
    # Main commands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Data processing command
    process_parser = subparsers.add_parser('process', help='Process data')
    process_parser.add_argument('--data_path', required=True, help='Path to input data CSV')
    process_parser.add_argument('--save', action='store_true', help='Save processed data')
    process_parser.add_argument('--vocab_size', type=int, default=1000, help='Vocabulary size')
    process_parser.add_argument('--seq_length', type=int, default=50, help='Sequence length')
    
    # Training command
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--data_path', help='Path to input data CSV')
    train_parser.add_argument('--processed_data', help='Path to processed data pickle')
    train_parser.add_argument('--model_name', default='sentiment_cnn', help='Model name for saving')
    train_parser.add_argument('--epochs', type=int, help='Number of training epochs')
    train_parser.add_argument('--batch_size', type=int, help='Batch size')
    train_parser.add_argument('--learning_rate', type=float, help='Learning rate')
    train_parser.add_argument('--embed_dim', type=int, help='Embedding dimension')
    
    # Inference command
    infer_parser = subparsers.add_parser('infer', help='Run inference')
    infer_parser.add_argument('--model_name', default='sentiment_cnn', help='Model name to load')
    infer_parser.add_argument('--text', help='Single text to analyze')
    infer_parser.add_argument('--texts_file', help='File with texts to analyze (one per line)')
    infer_parser.add_argument('--output', help='Output file for results')
    
    # Full pipeline command
    full_parser = subparsers.add_parser('full', help='Run complete pipeline')
    full_parser.add_argument('--data_path', required=True, help='Path to input data CSV')
    full_parser.add_argument('--model_name', default='sentiment_cnn', help='Model name for saving')
    full_parser.add_argument('--config', help='Configuration file (JSON)')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate trained model')
    eval_parser.add_argument('--model_name', default='sentiment_cnn', help='Model name to evaluate')
    eval_parser.add_argument('--test_data', help='Test data CSV file')
    
    return parser

def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize pipeline
    config_file = getattr(args, 'config', None)
    pipeline = MLPipeline(config_file)
    
    try:
        if args.command == 'process':
            # Update processing config if provided
            if hasattr(args, 'vocab_size') and args.vocab_size:
                pipeline.processing_config.max_vocab_size = args.vocab_size
            if hasattr(args, 'seq_length') and args.seq_length:
                pipeline.processing_config.max_seq_length = args.seq_length
            
            data = pipeline.run_data_processing(args.data_path, args.save)
            print(f"✅ Data processing completed. Vocabulary size: {len(data['vocab'])}")
        
        elif args.command == 'train':
            # Load or process data
            if args.processed_data:
                with open(args.processed_data, 'rb') as f:
                    data = pickle.load(f)
                print(f"✅ Loaded processed data from {args.processed_data}")
            elif args.data_path:
                data = pipeline.run_data_processing(args.data_path)
            else:
                print("❌ Either --data_path or --processed_data must be provided")
                return
            
            # Override config if provided
            if args.epochs:
                pipeline.train_config.num_epochs = args.epochs
            if args.batch_size:
                pipeline.train_config.batch_size = args.batch_size
            if args.learning_rate:
                pipeline.train_config.learning_rate = args.learning_rate
            if args.embed_dim:
                pipeline.model_config.embed_dim = args.embed_dim
            
            results = pipeline.run_model_training(data, args.model_name)
            print(f"✅ Training completed. Test accuracy: {results['test_results']['accuracy']:.4f}")
        
        elif args.command == 'infer':
            if args.text:
                texts = [args.text]
            elif args.texts_file:
                with open(args.texts_file, 'r') as f:
                    texts = [line.strip() for line in f if line.strip()]
            else:
                print("❌ Either --text or --texts_file must be provided")
                return
            
            results = pipeline.run_inference(texts, args.model_name)
            
            # Output results
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"✅ Results saved to {args.output}")
            else:
                print("\n" + "="*60)
                print("PREDICTION RESULTS")
                print("="*60)
                for i, result in enumerate(results):
                    print(f"\n{i+1}. Text: {result['text']}")
                    print(f"   Sentiment: {result['predicted_sentiment']}")
                    print(f"   Confidence: {result['confidence']:.3f}")
                    print(f"   Probabilities: {result['probability_distribution']}")
        
        elif args.command == 'full':
            results = pipeline.run_full_pipeline(args.data_path, args.model_name)
            print("🎉 Complete pipeline finished successfully!")
            print(f"✅ Final accuracy: {results['training_results']['test_results']['accuracy']:.4f}")
        
        elif args.command == 'evaluate':
            # Simple evaluation command
            if args.test_data:
                data = pipeline.run_data_processing(args.test_data, save_processed=False)
                results = pipeline.run_inference([text for text in data['X']], args.model_name)
                print(f"✅ Evaluated {len(results)} samples")
            else:
                print("❌ --test_data required for evaluation")
    
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
