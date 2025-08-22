#!/usr/bin/env python3
"""
Test Setup Script for Kishore Kumar Voice Conversion Model
Verifies that all components are working correctly
"""

import os
import sys
import yaml
import logging
from pathlib import Path
import importlib

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all required modules can be imported"""
    logger.info("🧪 Testing module imports...")
    
    required_modules = [
        'torch',
        'torchaudio', 
        'librosa',
        'numpy',
        'scipy',
        'soundfile',
        'fastapi',
        'uvicorn'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            logger.info(f"✅ {module}")
        except ImportError as e:
            logger.error(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        logger.error(f"❌ Failed to import: {failed_imports}")
        return False
    
    logger.info("✅ All required modules imported successfully")
    return True

def test_custom_modules():
    """Test if our custom modules can be imported"""
    logger.info("\n🧪 Testing custom module imports...")
    
    custom_modules = [
        'src.audio_processor',
        'src.voice_converter',
        'src.trainer',
        'src.api'
    ]
    
    failed_imports = []
    
    for module in custom_modules:
        try:
            importlib.import_module(module)
            logger.info(f"✅ {module}")
        except ImportError as e:
            logger.error(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        logger.error(f"❌ Failed to import custom modules: {failed_imports}")
        return False
    
    logger.info("✅ All custom modules imported successfully")
    return False

def test_configuration():
    """Test configuration file loading"""
    logger.info("\n🧪 Testing configuration...")
    
    try:
        with open("config.yaml", 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['model', 'audio', 'training', 'data', 'voice_conversion', 'paths']
        
        for key in required_keys:
            if key not in config:
                logger.error(f"❌ Missing configuration key: {key}")
                return False
        
        logger.info("✅ Configuration loaded successfully")
        logger.info(f"   - Model: {config['model']['name']}")
        logger.info(f"   - Sample rate: {config['audio']['sample_rate']}")
        logger.info(f"   - Batch size: {config['training']['batch_size']}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Configuration test failed: {e}")
        return False

def test_audio_files():
    """Test if audio files are accessible"""
    logger.info("\n🧪 Testing audio files...")
    
    audio_dir = Path("audio_files")
    
    if not audio_dir.exists():
        logger.error(f"❌ Audio directory not found: {audio_dir}")
        return False
    
    audio_files = list(audio_dir.glob('*.mp3'))
    
    if not audio_files:
        logger.error(f"❌ No MP3 files found in {audio_dir}")
        return False
    
    logger.info(f"✅ Found {len(audio_files)} audio files")
    
    # Check file sizes
    total_size = sum(f.stat().st_size for f in audio_files)
    total_size_mb = total_size / (1024 * 1024)
    
    logger.info(f"   - Total size: {total_size_mb:.2f} MB")
    logger.info(f"   - Average size: {total_size_mb/len(audio_files):.2f} MB per file")
    
    return True

def test_directories():
    """Test if required directories can be created"""
    logger.info("\n🧪 Testing directory creation...")
    
    test_dirs = [
        "models/checkpoints",
        "models/final_model", 
        "processed_data",
        "outputs",
        "logs",
        "temp"
    ]
    
    for dir_path in test_dirs:
        try:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"✅ {dir_path}")
        except Exception as e:
            logger.error(f"❌ Failed to create {dir_path}: {e}")
            return False
    
    logger.info("✅ All directories created successfully")
    return True

def test_basic_functionality():
    """Test basic functionality without full model loading"""
    logger.info("\n🧪 Testing basic functionality...")
    
    try:
        # Test audio processor initialization
        from src.audio_processor import AudioProcessor
        
        # Load minimal config for testing
        test_config = {
            'audio': {
                'sample_rate': 22050,
                'hop_length': 256,
                'win_length': 1024,
                'n_fft': 2048,
                'mel_channels': 80,
                'mel_fmin': 0,
                'mel_fmax': 8000,
                'segment_length': 8192,
                'overlap': 0.5
            }
        }
        
        audio_processor = AudioProcessor(test_config)
        logger.info("✅ Audio processor initialized successfully")
        
        # Test voice converter initialization
        from src.voice_converter import VoiceConverter
        
        voice_converter = VoiceConverter(test_config)
        logger.info("✅ Voice converter initialized successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Basic functionality test failed: {e}")
        return False

def main():
    """Main test function"""
    logger.info("🧪 Kishore Kumar Voice Conversion Model - Setup Test")
    logger.info("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Custom Modules", test_custom_modules),
        ("Configuration", test_configuration),
        ("Audio Files", test_audio_files),
        ("Directories", test_directories),
        ("Basic Functionality", test_basic_functionality)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                logger.info(f"✅ {test_name} PASSED")
            else:
                logger.error(f"❌ {test_name} FAILED")
        except Exception as e:
            logger.error(f"❌ {test_name} FAILED with exception: {e}")
    
    logger.info("\n" + "="*60)
    logger.info(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Setup is ready.")
        logger.info("\n🚀 Next steps:")
        logger.info("   1. Run: python demo.py")
        logger.info("   2. Run: python train.py")
        logger.info("   3. Run: python start_api.py")
    else:
        logger.error("❌ Some tests failed. Please fix the issues before proceeding.")
        sys.exit(1)

if __name__ == "__main__":
    main()
