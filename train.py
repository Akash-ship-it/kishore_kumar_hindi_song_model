#!/usr/bin/env python3
"""
Main Training Script for Kishore Kumar Voice Conversion Model
Trains the model on the 51 Kishore Kumar songs to learn his voice characteristics
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.trainer import TrainingManager
from src.voice_converter import VoiceConverter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        raise

def validate_config(config: dict) -> bool:
    """Validate configuration parameters"""
    required_keys = [
        'model', 'audio', 'training', 'data', 'voice_conversion', 'paths'
    ]
    
    for key in required_keys:
        if key not in config:
            logger.error(f"Missing required configuration key: {key}")
            return False
    
    # Validate audio parameters
    audio_config = config['audio']
    if audio_config['sample_rate'] <= 0:
        logger.error("Sample rate must be positive")
        return False
    
    if audio_config['mel_channels'] <= 0:
        logger.error("Mel channels must be positive")
        return False
    
    # Validate training parameters
    training_config = config['training']
    if training_config['batch_size'] <= 0:
        logger.error("Batch size must be positive")
        return False
    
    if training_config['learning_rate'] <= 0:
        logger.error("Learning rate must be positive")
        return False
    
    if training_config['epochs'] <= 0:
        logger.error("Number of epochs must be positive")
        return False
    
    logger.info("Configuration validation passed")
    return True

def check_audio_files(audio_dir: str) -> bool:
    """Check if audio files exist and are accessible"""
    audio_path = Path(audio_dir)
    
    if not audio_path.exists():
        logger.error(f"Audio directory does not exist: {audio_dir}")
        return False
    
    audio_files = list(audio_path.glob('*.mp3'))
    
    if not audio_files:
        logger.error(f"No MP3 files found in {audio_dir}")
        return False
    
    logger.info(f"Found {len(audio_files)} audio files in {audio_dir}")
    
    # Check file sizes
    total_size = sum(f.stat().st_size for f in audio_files)
    total_size_mb = total_size / (1024 * 1024)
    
    logger.info(f"Total dataset size: {total_size_mb:.2f} MB")
    
    return True

def setup_environment():
    """Setup training environment"""
    logger.info("Setting up training environment...")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
    else:
        logger.warning("CUDA not available, using CPU")
    
    # Check PyTorch version
    logger.info(f"PyTorch version: {torch.__version__}")
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    
    logger.info("Environment setup completed")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train Kishore Kumar Voice Conversion Model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume", 
        type=str, 
        default=None,
        help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--validate-only", 
        action="store_true",
        help="Only validate configuration and environment, don't train"
    )
    
    args = parser.parse_args()
    
    try:
        # Load and validate configuration
        logger.info("Starting Kishore Kumar Voice Conversion Model Training")
        logger.info("=" * 60)
        
        config = load_config(args.config)
        
        if not validate_config(config):
            logger.error("Configuration validation failed")
            sys.exit(1)
        
        # Check audio files
        audio_dir = config['paths']['audio_files']
        if not check_audio_files(audio_dir):
            logger.error("Audio files check failed")
            sys.exit(1)
        
        # Setup environment
        setup_environment()
        
        if args.validate_only:
            logger.info("Validation completed successfully. Exiting.")
            return
        
        # Initialize training manager
        logger.info("Initializing training manager...")
        training_manager = TrainingManager(config)
        
        # Print model summary
        logger.info(training_manager.get_model_summary())
        
        # Start training
        logger.info("Starting training process...")
        training_manager.start_training(resume_from=args.resume)
        
        logger.info("Training completed successfully!")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        logger.exception("Full traceback:")
        sys.exit(1)

if __name__ == "__main__":
    main()
