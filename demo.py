#!/usr/bin/env python3
"""
Demo Script for Kishore Kumar Voice Conversion Model
Showcases the voice conversion capabilities with sample audio
"""

import os
import sys
import yaml
import logging
import time
from pathlib import Path
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.voice_converter import VoiceConversionPipeline
from src.audio_processor import AudioProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        raise

def demo_audio_processing(config: dict):
    """Demonstrate audio processing capabilities"""
    logger.info("🎵 Demo: Audio Processing Capabilities")
    logger.info("=" * 50)
    
    try:
        # Initialize audio processor
        audio_processor = AudioProcessor(config)
        
        # Get sample audio file
        audio_dir = Path(config['paths']['audio_files'])
        audio_files = list(audio_dir.glob('*.mp3'))
        
        if not audio_files:
            logger.warning("No audio files found for demo")
            return
        
        # Use first audio file for demo
        sample_file = audio_files[0]
        logger.info(f"Processing sample file: {sample_file.name}")
        
        # Process audio
        start_time = time.time()
        processed = audio_processor.preprocess_audio(str(sample_file), augment=False)
        processing_time = time.time() - start_time
        
        # Display results
        logger.info(f"✅ Audio processing completed in {processing_time:.2f}s")
        logger.info(f"📊 Audio duration: {processed['duration']:.2f}s")
        logger.info(f"🎵 Sample rate: {processed['sample_rate']}Hz")
        logger.info(f"📈 Mel spectrogram shape: {processed['mel_spectrogram'].shape}")
        logger.info(f"🎼 MFCC shape: {processed['mfcc'].shape}")
        
        # Audio statistics
        stats = audio_processor.get_audio_statistics(processed['audio'])
        logger.info(f"📊 Audio statistics:")
        logger.info(f"   - Mean amplitude: {stats['mean']:.4f}")
        logger.info(f"   - RMS energy: {stats['rms']:.4f}")
        logger.info(f"   - Zero crossings: {stats['zero_crossings']}")
        
        logger.info("🎉 Audio processing demo completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Audio processing demo failed: {e}")

def demo_voice_conversion(config: dict):
    """Demonstrate voice conversion capabilities"""
    logger.info("\n🎤 Demo: Voice Conversion Capabilities")
    logger.info("=" * 50)
    
    try:
        # Initialize voice conversion pipeline
        logger.info("Initializing voice conversion pipeline...")
        pipeline = VoiceConversionPipeline(config)
        
        # Get sample audio file
        audio_dir = Path(config['paths']['audio_files'])
        audio_files = list(audio_dir.glob('*.mp3'))
        
        if not audio_files:
            logger.warning("No audio files found for demo")
            return
        
        # Use a different audio file for conversion demo
        sample_file = audio_files[1] if len(audio_files) > 1 else audio_files[0]
        logger.info(f"Converting sample file: {sample_file.name}")
        
        # Create output directory
        output_dir = Path(config['paths']['outputs'])
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / f"demo_converted_{sample_file.stem}.wav"
        
        # Perform voice conversion
        logger.info("🔄 Starting voice conversion...")
        start_time = time.time()
        
        converted_path = pipeline.convert_song(
            input_path=str(sample_file),
            output_path=str(output_file),
            target_speaker_id=0,  # Kishore Kumar
            enhance_quality=True
        )
        
        conversion_time = time.time() - start_time
        
        logger.info(f"✅ Voice conversion completed in {conversion_time:.2f}s")
        logger.info(f"📁 Output saved to: {converted_path}")
        
        # File size comparison
        original_size = sample_file.stat().st_size / (1024 * 1024)  # MB
        converted_size = Path(converted_path).stat().st_size / (1024 * 1024)  # MB
        
        logger.info(f"📊 File sizes:")
        logger.info(f"   - Original: {original_size:.2f} MB")
        logger.info(f"   - Converted: {converted_size:.2f} MB")
        
        logger.info("🎉 Voice conversion demo completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Voice conversion demo failed: {e}")

def demo_batch_processing(config: dict):
    """Demonstrate batch processing capabilities"""
    logger.info("\n🔄 Demo: Batch Processing Capabilities")
    logger.info("=" * 50)
    
    try:
        # Initialize voice conversion pipeline
        pipeline = VoiceConversionPipeline(config)
        
        # Get audio files
        audio_dir = Path(config['paths']['audio_files'])
        audio_files = list(audio_dir.glob('*.mp3'))
        
        if not audio_files:
            logger.warning("No audio files found for demo")
            return
        
        # Limit to 3 files for demo
        demo_files = audio_files[:3]
        logger.info(f"Processing {len(demo_files)} files in batch...")
        
        # Create output directory
        output_dir = Path(config['paths']['outputs']) / "batch_demo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process files
        start_time = time.time()
        converted_files = []
        
        for i, audio_file in enumerate(demo_files, 1):
            logger.info(f"🔄 Converting file {i}/{len(demo_files)}: {audio_file.name}")
            
            output_file = output_dir / f"batch_converted_{audio_file.stem}.wav"
            
            try:
                converted_path = pipeline.convert_song(
                    input_path=str(audio_file),
                    output_path=str(output_file),
                    target_speaker_id=0,
                    enhance_quality=True
                )
                converted_files.append(converted_path)
                logger.info(f"✅ Successfully converted: {audio_file.name}")
                
            except Exception as e:
                logger.warning(f"⚠️ Failed to convert {audio_file.name}: {e}")
                continue
        
        batch_time = time.time() - start_time
        
        logger.info(f"🎉 Batch processing completed in {batch_time:.2f}s")
        logger.info(f"📊 Successfully converted: {len(converted_files)}/{len(demo_files)} files")
        
        if converted_files:
            logger.info("📁 Converted files:")
            for file_path in converted_files:
                logger.info(f"   - {Path(file_path).name}")
        
    except Exception as e:
        logger.error(f"❌ Batch processing demo failed: {e}")

def demo_quality_enhancement(config: dict):
    """Demonstrate quality enhancement capabilities"""
    logger.info("\n✨ Demo: Quality Enhancement Capabilities")
    logger.info("=" * 50)
    
    try:
        # Initialize audio processor
        audio_processor = AudioProcessor(config)
        
        # Get sample audio file
        audio_dir = Path(config['paths']['audio_files'])
        audio_files = list(audio_dir.glob('*.mp3'))
        
        if not audio_files:
            logger.warning("No audio files found for demo")
            return
        
        sample_file = audio_files[2] if len(audio_files) > 2 else audio_files[0]
        logger.info(f"Enhancing audio quality for: {sample_file.name}")
        
        # Load and process audio
        audio, sr = audio_processor.load_audio(str(sample_file))
        
        # Apply quality enhancement
        logger.info("🔄 Applying quality enhancement...")
        start_time = time.time()
        
        enhanced_audio = audio_processor._enhance_audio_quality(audio)
        
        enhancement_time = time.time() - start_time
        
        # Save enhanced audio
        output_dir = Path(config['paths']['outputs'])
        output_dir.mkdir(exist_ok=True)
        
        enhanced_file = output_dir / f"enhanced_{sample_file.stem}.wav"
        audio_processor.save_processed_audio(enhanced_audio, str(enhanced_file), sr)
        
        logger.info(f"✅ Quality enhancement completed in {enhancement_time:.2f}s")
        logger.info(f"📁 Enhanced audio saved to: {enhanced_file}")
        
        # Compare statistics
        original_stats = audio_processor.get_audio_statistics(audio)
        enhanced_stats = audio_processor.get_audio_statistics(enhanced_audio)
        
        logger.info(f"📊 Quality comparison:")
        logger.info(f"   - Original RMS: {original_stats['rms']:.4f}")
        logger.info(f"   - Enhanced RMS: {enhanced_stats['rms']:.4f}")
        logger.info(f"   - Improvement: {((enhanced_stats['rms'] - original_stats['rms']) / original_stats['rms'] * 100):.1f}%")
        
        logger.info("🎉 Quality enhancement demo completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Quality enhancement demo failed: {e}")

def main():
    """Main demo function"""
    logger.info("🎵 Kishore Kumar Voice Conversion Model - Demo")
    logger.info("=" * 60)
    
    try:
        # Load configuration
        config = load_config()
        
        # Check if audio files exist
        audio_dir = Path(config['paths']['audio_files'])
        if not audio_dir.exists() or not list(audio_dir.glob('*.mp3')):
            logger.error("❌ No audio files found. Please ensure audio_files/ directory contains MP3 files.")
            return
        
        # Run demos
        demo_audio_processing(config)
        demo_voice_conversion(config)
        demo_batch_processing(config)
        demo_quality_enhancement(config)
        
        logger.info("\n🎉 All demos completed successfully!")
        logger.info("=" * 60)
        logger.info("📁 Check the 'outputs/' directory for converted files")
        logger.info("🚀 Ready to convert your own songs to Kishore Kumar's voice!")
        
    except Exception as e:
        logger.error(f"❌ Demo failed with error: {e}")
        logger.exception("Full traceback:")

if __name__ == "__main__":
    main()
