"""
Audio Processing Module for Voice Conversion
Handles audio loading, preprocessing, feature extraction, and augmentation
"""

import os
import librosa
import numpy as np
import soundfile as sf
from typing import Tuple, List, Optional, Dict
import torch
import torchaudio
from pydub import AudioSegment
import pyloudnorm as pyln
from scipy import signal
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioProcessor:
    """Professional audio processing class for voice conversion"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.sample_rate = config['audio']['sample_rate']
        self.hop_length = config['audio']['hop_length']
        self.win_length = config['audio']['win_length']
        self.n_fft = config['audio']['n_fft']
        self.mel_channels = config['audio']['mel_channels']
        self.mel_fmin = config['audio']['mel_fmin']
        self.mel_fmax = config['audio']['mel_fmax']
        self.segment_length = config['audio']['segment_length']
        self.overlap = config['audio']['overlap']
        
        # Initialize loudness meter
        self.loudness_meter = pyln.Meter(self.sample_rate)
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file with proper error handling
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            # Try librosa first
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            logger.info(f"Loaded {file_path} with sample rate {sr}")
            return audio, sr
        except Exception as e:
            try:
                # Fallback to soundfile
                audio, sr = sf.read(file_path)
                if len(audio.shape) > 1:
                    audio = audio[:, 0]  # Take first channel if stereo
                if sr != self.sample_rate:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                logger.info(f"Loaded {file_path} with soundfile, resampled to {self.sample_rate}")
                return audio, self.sample_rate
            except Exception as e2:
                logger.error(f"Failed to load {file_path}: {e2}")
                raise
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target loudness"""
        try:
            # Calculate current loudness
            current_loudness = pyln.loudness(audio)
            target_loudness = -23.0  # Standard loudness
            
            # Normalize
            gain = target_loudness - current_loudness
            normalized_audio = pyln.normalize.loudness(audio, current_loudness, target_loudness)
            
            # Prevent clipping
            max_val = np.max(np.abs(normalized_audio))
            if max_val > 0.95:
                normalized_audio = normalized_audio * (0.95 / max_val)
                
            return normalized_audio
        except Exception as e:
            logger.warning(f"Loudness normalization failed: {e}, using RMS normalization")
            return self._rms_normalize(audio)
    
    def _rms_normalize(self, audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
        """Fallback RMS normalization"""
        rms = np.sqrt(np.mean(audio**2))
        if rms > 0:
            return audio * (target_rms / rms)
        return audio
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram features"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.mel_channels,
            fmin=self.mel_fmin,
            fmax=self.mel_fmax
        )
        
        # Convert to log scale
        mel_spec = np.log(mel_spec + 1e-9)
        return mel_spec
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            hop_length=self.hop_length
        )
        return mfcc
    
    def extract_pitch(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract pitch (F0) and voiced flag"""
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sample_rate,
            hop_length=self.hop_length
        )
        return f0, voiced_flag
    
    def segment_audio(self, audio: np.ndarray) -> List[np.ndarray]:
        """Segment audio into overlapping chunks"""
        segments = []
        hop_samples = int(self.segment_length * (1 - self.overlap))
        
        for i in range(0, len(audio) - self.segment_length + 1, hop_samples):
            segment = audio[i:i + self.segment_length]
            if len(segment) == self.segment_length:
                segments.append(segment)
        
        return segments
    
    def augment_audio(self, audio: np.ndarray) -> List[np.ndarray]:
        """Apply audio augmentation techniques"""
        augmented = [audio]
        
        # Pitch shift
        for shift in [-2, 2]:  # Semitones
            shifted = librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=shift)
            augmented.append(shifted)
        
        # Time stretch
        for rate in [0.9, 1.1]:
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            # Pad or trim to maintain length
            if len(stretched) > len(audio):
                stretched = stretched[:len(audio)]
            else:
                stretched = np.pad(stretched, (0, len(audio) - len(stretched)))
            augmented.append(stretched)
        
        # Add noise
        noise_level = 0.005
        noise = np.random.normal(0, noise_level, len(audio))
        noisy = audio + noise
        augmented.append(noisy)
        
        return augmented
    
    def preprocess_audio(self, file_path: str, augment: bool = False) -> Dict:
        """
        Complete audio preprocessing pipeline
        
        Args:
            file_path: Path to audio file
            augment: Whether to apply augmentation
            
        Returns:
            Dictionary containing processed audio data and features
        """
        logger.info(f"Preprocessing {file_path}")
        
        # Load and normalize
        audio, sr = self.load_audio(file_path)
        audio = self.normalize_audio(audio)
        
        # Extract features
        mel_spec = self.extract_mel_spectrogram(audio)
        mfcc = self.extract_mfcc(audio)
        f0, voiced_flag = self.extract_pitch(audio)
        
        # Segment audio
        segments = self.segment_audio(audio)
        
        result = {
            'file_path': file_path,
            'audio': audio,
            'sample_rate': sr,
            'mel_spectrogram': mel_spec,
            'mfcc': mfcc,
            'pitch': f0,
            'voiced_flag': voiced_flag,
            'segments': segments,
            'duration': len(audio) / sr
        }
        
        if augment:
            augmented_segments = []
            for segment in segments:
                augmented = self.augment_audio(segment)
                augmented_segments.extend(augmented)
            result['augmented_segments'] = augmented_segments
        
        logger.info(f"Preprocessing completed for {file_path}")
        return result
    
    def save_processed_audio(self, audio: np.ndarray, file_path: str, sample_rate: int = None):
        """Save processed audio to file"""
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        try:
            sf.write(file_path, audio, sample_rate)
            logger.info(f"Saved processed audio to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save audio: {e}")
            raise
    
    def get_audio_statistics(self, audio: np.ndarray) -> Dict:
        """Get comprehensive audio statistics"""
        return {
            'duration': len(audio) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'mean': np.mean(audio),
            'std': np.std(audio),
            'min': np.min(audio),
            'max': np.max(audio),
            'rms': np.sqrt(np.mean(audio**2)),
            'zero_crossings': np.sum(np.diff(np.sign(audio)) != 0),
            'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)),
            'spectral_bandwidth': np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate))
        }
