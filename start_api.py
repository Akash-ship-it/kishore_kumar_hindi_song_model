#!/usr/bin/env python3
"""
Startup Script for Kishore Kumar Voice Conversion API
Launches the FastAPI web service for voice conversion
"""

import os
import sys
import yaml
import logging
import uvicorn
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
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

def check_dependencies():
    """Check if all required dependencies are available"""
    logger.info("Checking dependencies...")
    
    try:
        import torch
        import torchaudio
        import librosa
        import fastapi
        import uvicorn
        
        logger.info("✅ All core dependencies are available")
        
        # Check CUDA availability
        if torch.cuda.is_available():
            logger.info(f"🚀 CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("⚠️ CUDA not available, using CPU")
            
    except ImportError as e:
        logger.error(f"❌ Missing dependency: {e}")
        logger.error("Please install all dependencies: pip install -r requirements.txt")
        return False
    
    return True

def check_audio_files(config: dict):
    """Check if audio files are available"""
    audio_dir = Path(config['paths']['audio_files'])
    
    if not audio_dir.exists():
        logger.error(f"❌ Audio directory not found: {audio_dir}")
        return False
    
    audio_files = list(audio_dir.glob('*.mp3'))
    
    if not audio_files:
        logger.error(f"❌ No MP3 files found in {audio_dir}")
        return False
    
    logger.info(f"✅ Found {len(audio_files)} audio files")
    return True

def create_directories(config: dict):
    """Create necessary directories"""
    logger.info("Creating necessary directories...")
    
    directories = [
        config['paths']['outputs'],
        config['paths']['temp'],
        config['paths']['logs'],
        config['model']['checkpoint_path'],
        config['model']['model_path']
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"✅ Created directory: {directory}")

def start_api_server(config: dict, host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Start the FastAPI server"""
    logger.info("🚀 Starting Kishore Kumar Voice Conversion API Server")
    logger.info("=" * 60)
    
    try:
        # Start uvicorn server
        uvicorn.run(
            "src.api:app",
            host=host,
            port=port,
            reload=reload,
            log_level="info",
            access_log=True
        )
        
    except Exception as e:
        logger.error(f"❌ Failed to start API server: {e}")
        raise

def main():
    """Main startup function"""
    parser = argparse.ArgumentParser(description="Start Kishore Kumar Voice Conversion API")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--host", 
        type=str, 
        default="0.0.0.0",
        help="Host to bind the server to"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=8000,
        help="Port to bind the server to"
    )
    parser.add_argument(
        "--reload", 
        action="store_true",
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--check-only", 
        action="store_true",
        help="Only check dependencies and configuration, don't start server"
    )
    
    args = parser.parse_args()
    
    try:
        logger.info("🎵 Kishore Kumar Voice Conversion API - Startup")
        logger.info("=" * 60)
        
        # Load configuration
        config = load_config(args.config)
        
        # Check dependencies
        if not check_dependencies():
            logger.error("❌ Dependency check failed")
            sys.exit(1)
        
        # Check audio files
        if not check_audio_files(config):
            logger.error("❌ Audio files check failed")
            sys.exit(1)
        
        # Create directories
        create_directories(config)
        
        if args.check_only:
            logger.info("✅ All checks passed successfully!")
            logger.info("🚀 Ready to start the API server")
            return
        
        # Display server information
        logger.info("📋 Server Configuration:")
        logger.info(f"   - Host: {args.host}")
        logger.info(f"   - Port: {args.port}")
        logger.info(f"   - Reload: {args.reload}")
        logger.info(f"   - Model: {config['model']['name']}")
        logger.info(f"   - Audio files: {len(list(Path(config['paths']['audio_files']).glob('*.mp3')))}")
        
        # Start the API server
        start_api_server(config, args.host, args.port, args.reload)
        
    except KeyboardInterrupt:
        logger.info("🛑 Server startup interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Server startup failed: {e}")
        logger.exception("Full traceback:")
        sys.exit(1)

if __name__ == "__main__":
    main()
