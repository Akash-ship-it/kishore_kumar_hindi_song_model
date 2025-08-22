#!/usr/bin/env python3
"""
Inference Script for Kishore Kumar Voice Conversion Model
Convert any Hindi song to Kishore Kumar's voice using the trained model
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
import torch
import soundfile as sf
import librosa
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.voice_converter import VoiceConversionPipeline
from src.audio_processor import AudioProcessor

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

def convert_single_song(pipeline: VoiceConversionPipeline, 
                       input_path: str, 
                       output_path: str,
                       enhance_quality: bool = True) -> str:
    """Convert a single song to Kishore Kumar's voice"""
    logger.info(f"Converting {input_path} to Kishore Kumar's voice...")
    
    try:
        # Convert the song
        converted_path = pipeline.convert_song(
            input_path=input_path,
            output_path=output_path,
            target_speaker_id=0,  # 0 for Kishore Kumar
            enhance_quality=enhance_quality
        )
        
        logger.info(f"Conversion completed: {converted_path}")
        return converted_path
        
    except Exception as e:
        logger.error(f"Conversion failed: {e}")
        raise

def batch_convert_songs(pipeline: VoiceConversionPipeline,
                       input_dir: str,
                       output_dir: str,
                       enhance_quality: bool = True) -> list:
    """Convert multiple songs in batch"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all audio files
    audio_extensions = {'.mp3', '.wav', '.flac', '.m4a', '.ogg'}
    audio_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in audio_extensions]
    
    if not audio_files:
        logger.warning(f"No audio files found in {input_dir}")
        return []
    
    logger.info(f"Found {len(audio_files)} audio files for batch conversion")
    
    converted_files = []
    
    for audio_file in audio_files:
        try:
            # Create output filename
            output_filename = f"kishore_kumar_{audio_file.stem}.wav"
            output_file_path = output_path / output_filename
            
            logger.info(f"Converting {audio_file.name}...")
            
            # Convert the song
            converted_path = pipeline.convert_song(
                input_path=str(audio_file),
                output_path=str(output_file_path),
                target_speaker_id=0,
                enhance_quality=enhance_quality
            )
            
            converted_files.append(converted_path)
            logger.info(f"Successfully converted {audio_file.name}")
            
        except Exception as e:
            logger.error(f"Failed to convert {audio_file.name}: {e}")
            continue
    
    logger.info(f"Batch conversion completed: {len(converted_files)}/{len(audio_files)} files")
    return converted_files

def analyze_audio_quality(audio_path: str, audio_processor: AudioProcessor) -> dict:
    """Analyze audio quality and characteristics"""
    logger.info(f"Analyzing audio quality of {audio_path}")
    
    try:
        # Load and analyze audio
        audio, sr = audio_processor.load_audio(audio_path)
        stats = audio_processor.get_audio_statistics(audio)
        
        # Extract additional features
        mel_spec = audio_processor.extract_mel_spectrogram(audio)
        mfcc = audio_processor.extract_mfcc(audio)
        f0, voiced_flag = audio_processor.extract_pitch(audio)
        
        analysis = {
            'file_path': audio_path,
            'basic_stats': stats,
            'mel_spectrogram_shape': mel_spec.shape,
            'mfcc_shape': mfcc.shape,
            'pitch_info': {
                'mean_f0': float(np.mean(f0[~np.isnan(f0)]) if len(f0[~np.isnan(f0)]) > 0 else 0),
                'f0_range': [float(np.min(f0[~np.isnan(f0)]) if len(f0[~np.isnan(f0)]) > 0 else 0,
                            float(np.max(f0[~np.isnan(f0)]) if len(f0[~np.isnan(f0)]) > 0 else 0],
                'voiced_ratio': float(np.mean(voiced_flag))
            }
        }
        
        logger.info("Audio analysis completed")
        return analysis
        
    except Exception as e:
        logger.error(f"Audio analysis failed: {e}")
        raise

def compare_audio_files(original_path: str, 
                       converted_path: str, 
                       audio_processor: AudioProcessor) -> dict:
    """Compare original and converted audio files"""
    logger.info("Comparing original and converted audio files...")
    
    try:
        # Analyze both files
        original_analysis = analyze_audio_quality(original_path, audio_processor)
        converted_analysis = analyze_audio_quality(converted_path, audio_processor)
        
        # Calculate differences
        comparison = {
            'original': original_analysis,
            'converted': converted_analysis,
            'differences': {
                'duration_change': converted_analysis['basic_stats']['duration'] - 
                                 original_analysis['basic_stats']['duration'],
                'pitch_shift': converted_analysis['pitch_info']['mean_f0'] - 
                              original_analysis['pitch_info']['mean_f0'],
                'energy_change': converted_analysis['basic_stats']['rms'] - 
                               original_analysis['basic_stats']['rms']
            }
        }
        
        logger.info("Audio comparison completed")
        return comparison
        
    except Exception as e:
        logger.error(f"Audio comparison failed: {e}")
        raise

def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description="Convert songs to Kishore Kumar's voice")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--input", 
        type=str, 
        required=True,
        help="Input audio file or directory"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        required=True,
        help="Output file or directory"
    )
    parser.add_argument(
        "--batch", 
        action="store_true",
        help="Process input as directory (batch mode)"
    )
    parser.add_argument(
        "--enhance-quality", 
        action="store_true",
        default=True,
        help="Apply quality enhancement"
    )
    parser.add_argument(
        "--analyze", 
        action="store_true",
        help="Analyze audio quality before and after conversion"
    )
    parser.add_argument(
        "--model-path", 
        type=str, 
        default=None,
        help="Path to trained model (overrides config)"
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        logger.info("Starting Kishore Kumar Voice Conversion Inference")
        logger.info("=" * 60)
        
        config = load_config(args.config)
        
        # Override model path if specified
        if args.model_path:
            config['model']['model_path'] = args.model_path
        
        # Initialize voice conversion pipeline
        logger.info("Initializing voice conversion pipeline...")
        pipeline = VoiceConversionPipeline(config, model_path=config['model']['model_path'])
        
        # Initialize audio processor
        audio_processor = AudioProcessor(config)
        
        if args.batch:
            # Batch conversion mode
            if not os.path.isdir(args.input):
                logger.error(f"Input path {args.input} is not a directory")
                sys.exit(1)
            
            logger.info(f"Starting batch conversion from {args.input} to {args.output}")
            converted_files = batch_convert_songs(
                pipeline, args.input, args.output, args.enhance_quality
            )
            
            if args.analyze and converted_files:
                logger.info("Analyzing converted files...")
                for converted_file in converted_files:
                    # Find corresponding original file
                    original_filename = converted_file.split('kishore_kumar_')[-1].replace('.wav', '')
                    original_file = Path(args.input) / f"{original_filename}.mp3"
                    
                    if original_file.exists():
                        try:
                            comparison = compare_audio_files(
                                str(original_file), converted_file, audio_processor
                            )
                            logger.info(f"Analysis for {original_filename}: {comparison['differences']}")
                        except Exception as e:
                            logger.warning(f"Failed to analyze {original_filename}: {e}")
        
        else:
            # Single file conversion mode
            if not os.path.isfile(args.input):
                logger.error(f"Input path {args.input} is not a file")
                sys.exit(1)
            
            logger.info(f"Converting single file: {args.input}")
            converted_path = convert_single_song(
                pipeline, args.input, args.output, args.enhance_quality
            )
            
            if args.analyze:
                logger.info("Analyzing audio quality...")
                try:
                    comparison = compare_audio_files(args.input, converted_path, audio_processor)
                    logger.info("Audio comparison results:")
                    logger.info(f"Duration change: {comparison['differences']['duration_change']:.2f}s")
                    logger.info(f"Pitch shift: {comparison['differences']['pitch_shift']:.2f}Hz")
                    logger.info(f"Energy change: {comparison['differences']['energy_change']:.4f}")
                except Exception as e:
                    logger.warning(f"Audio analysis failed: {e}")
        
        logger.info("Voice conversion completed successfully!")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.info("Inference interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Inference failed with error: {e}")
        logger.exception("Full traceback:")
        sys.exit(1)

if __name__ == "__main__":
    main()
