"""
Voice Conversion Module for Kishore Kumar Voice Cloning
Implements state-of-the-art voice conversion using transformer-based architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
from transformers import AutoTokenizer, AutoModel
import librosa
import soundfile as sf

logger = logging.getLogger(__name__)

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for voice conversion"""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and reshape
        Q = self.w_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.w_o(context)
        return output, attention_weights

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TransformerBlock(nn.Module):
    """Transformer block with self-attention and feed-forward"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class VoiceConverter(nn.Module):
    """Main voice conversion model"""
    
    def __init__(self, config: Dict):
        super().__init__()
        
        # Audio parameters
        self.sample_rate = config['audio']['sample_rate']
        self.mel_channels = config['audio']['mel_channels']
        self.hop_length = config['audio']['hop_length']
        
        # Model parameters
        self.d_model = 512
        self.n_heads = 8
        self.n_layers = 6
        self.d_ff = 2048
        self.dropout = 0.1
        
        # Encoder
        self.mel_encoder = nn.Sequential(
            nn.Conv1d(self.mel_channels, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, self.d_model, kernel_size=3, padding=1)
        )
        
        # Speaker embedding
        self.speaker_embedding = nn.Embedding(1000, self.d_model)  # Support up to 1000 speakers
        
        # Transformer layers
        self.pos_encoding = PositionalEncoding(self.d_model)
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(self.d_model, self.n_heads, self.d_ff, self.dropout)
            for _ in range(self.n_layers)
        ])
        
        # Decoder
        self.mel_decoder = nn.Sequential(
            nn.Conv1d(self.d_model, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, self.mel_channels, kernel_size=3, padding=1)
        )
        
        # Post-processing
        self.post_net = nn.Sequential(
            nn.Conv1d(self.mel_channels, 512, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Conv1d(512, 512, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Conv1d(512, self.mel_channels, kernel_size=5, padding=2),
            nn.Dropout(0.5)
        )
        
        # Vocoder (Griffin-Lim for inference)
        self.griffin_lim_iterations = 60
        
    def forward(self, mel_input, speaker_ids, mask=None):
        """
        Forward pass of the voice converter
        
        Args:
            mel_input: Input mel spectrogram [batch, mel_channels, time]
            speaker_ids: Speaker IDs for target voice [batch]
            mask: Attention mask
            
        Returns:
            Converted mel spectrogram
        """
        batch_size, _, time_steps = mel_input.size()
        
        # Encode mel spectrogram
        mel_encoded = self.mel_encoder(mel_input)  # [batch, d_model, time]
        mel_encoded = mel_encoded.transpose(1, 2)  # [batch, time, d_model]
        
        # Add speaker embedding
        speaker_emb = self.speaker_embedding(speaker_ids)  # [batch, d_model]
        speaker_emb = speaker_emb.unsqueeze(1).expand(-1, time_steps, -1)
        mel_encoded = mel_encoded + speaker_emb
        
        # Add positional encoding
        mel_encoded = self.pos_encoding(mel_encoded.transpose(0, 1)).transpose(0, 1)
        
        # Apply transformer layers
        transformer_output = mel_encoded
        for transformer_layer in self.transformer_layers:
            transformer_output = transformer_layer(transformer_output, mask)
        
        # Decode mel spectrogram
        mel_decoded = self.mel_decoder(transformer_output.transpose(1, 2))
        
        # Post-processing
        mel_post = self.post_net(mel_decoded)
        mel_output = mel_decoded + mel_post
        
        return mel_output
    
    def convert_voice(self, audio_path: str, target_speaker_id: int = 0) -> np.ndarray:
        """
        Convert voice of input audio to target speaker
        
        Args:
            audio_path: Path to input audio file
            target_speaker_id: ID of target speaker (Kishore Kumar = 0)
            
        Returns:
            Converted audio as numpy array
        """
        self.eval()
        
        with torch.no_grad():
            # Load and preprocess audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Extract mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.mel_channels,
                hop_length=self.hop_length
            )
            mel_spec = np.log(mel_spec + 1e-9)
            
            # Convert to tensor
            mel_tensor = torch.FloatTensor(mel_spec).unsqueeze(0)  # [1, mel_channels, time]
            speaker_tensor = torch.LongTensor([target_speaker_id])
            
            # Move to device if available
            device = next(self.parameters()).device
            mel_tensor = mel_tensor.to(device)
            speaker_tensor = speaker_tensor.to(device)
            
            # Forward pass
            converted_mel = self.forward(mel_tensor, speaker_tensor)
            converted_mel = converted_mel.squeeze(0).cpu().numpy()
            
            # Convert mel to linear spectrogram
            converted_mel = np.exp(converted_mel) - 1e-9
            linear_spec = librosa.feature.inverse.mel_to_stft(
                converted_mel,
                sr=self.sample_rate,
                hop_length=self.hop_length
            )
            
            # Griffin-Lim reconstruction
            audio_reconstructed = librosa.griffinlim(
                linear_spec,
                hop_length=self.hop_length,
                n_iter=self.griffin_lim_iterations
            )
            
            return audio_reconstructed
    
    def save_model(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config if hasattr(self, 'config') else None
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Model loaded from {path}")

class VoiceConversionPipeline:
    """Complete pipeline for voice conversion"""
    
    def __init__(self, config: Dict, model_path: Optional[str] = None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = VoiceConverter(config).to(self.device)
        
        if model_path:
            self.model.load_model(model_path)
        
        # Initialize audio processor
        from .audio_processor import AudioProcessor
        self.audio_processor = AudioProcessor(config)
        
        logger.info(f"Voice conversion pipeline initialized on {self.device}")
    
    def convert_song(self, input_path: str, output_path: str, 
                    target_speaker_id: int = 0, enhance_quality: bool = True) -> str:
        """
        Convert a complete song to target voice
        
        Args:
            input_path: Path to input audio file
            output_path: Path to save converted audio
            target_speaker_id: Target speaker ID (0 for Kishore Kumar)
            enhance_quality: Whether to apply quality enhancement
            
        Returns:
            Path to converted audio file
        """
        logger.info(f"Converting {input_path} to Kishore Kumar's voice")
        
        try:
            # Convert voice
            converted_audio = self.model.convert_voice(input_path, target_speaker_id)
            
            # Quality enhancement
            if enhance_quality:
                converted_audio = self._enhance_audio_quality(converted_audio)
            
            # Save converted audio
            sf.write(output_path, converted_audio, self.config['audio']['sample_rate'])
            
            logger.info(f"Voice conversion completed: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Voice conversion failed: {e}")
            raise
    
    def _enhance_audio_quality(self, audio: np.ndarray) -> np.ndarray:
        """Apply audio quality enhancement techniques"""
        # Noise reduction
        audio = self._reduce_noise(audio)
        
        # Dynamic range compression
        audio = self._compress_dynamic_range(audio)
        
        # High-frequency enhancement
        audio = self._enhance_high_frequencies(audio)
        
        return audio
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """Reduce background noise using spectral gating"""
        # Simple noise reduction using spectral gating
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        
        # Estimate noise from first few frames
        noise_estimate = np.mean(magnitude[:, :10], axis=1, keepdims=True)
        
        # Apply spectral gating
        gate_threshold = 2.0
        gain = np.maximum(1 - gate_threshold * noise_estimate / (magnitude + 1e-8), 0)
        magnitude_filtered = magnitude * gain
        
        # Reconstruct audio
        stft_filtered = magnitude_filtered * np.exp(1j * np.angle(stft))
        audio_filtered = librosa.istft(stft_filtered)
        
        return audio_filtered
    
    def _compress_dynamic_range(self, audio: np.ndarray, threshold: float = -20.0, ratio: float = 4.0) -> np.ndarray:
        """Apply dynamic range compression"""
        # Convert to dB
        db = 20 * np.log10(np.abs(audio) + 1e-8)
        
        # Apply compression
        mask = db > threshold
        db[mask] = threshold + (db[mask] - threshold) / ratio
        
        # Convert back to linear scale
        audio_compressed = np.sign(audio) * (10 ** (db / 20))
        
        return audio_compressed
    
    def _enhance_high_frequencies(self, audio: np.ndarray, enhancement_factor: float = 1.2) -> np.ndarray:
        """Enhance high frequencies for better clarity"""
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        
        # Create high-frequency enhancement filter
        freqs = librosa.fft_frequencies(sr=self.config['audio']['sample_rate'])
        enhancement_filter = np.ones_like(magnitude)
        
        # Apply enhancement to frequencies above 2000 Hz
        high_freq_mask = freqs > 2000
        enhancement_filter[high_freq_mask] = enhancement_factor
        
        # Apply filter
        magnitude_enhanced = magnitude * enhancement_filter
        
        # Reconstruct audio
        stft_enhanced = magnitude_enhanced * np.exp(1j * np.angle(stft))
        audio_enhanced = librosa.istft(stft_enhanced)
        
        return audio_enhanced
    
    def batch_convert(self, input_files: List[str], output_dir: str, 
                     target_speaker_id: int = 0) -> List[str]:
        """Convert multiple audio files in batch"""
        output_files = []
        
        for input_file in input_files:
            filename = os.path.basename(input_file)
            output_file = os.path.join(output_dir, f"converted_{filename}")
            
            try:
                converted_path = self.convert_song(input_file, output_file, target_speaker_id)
                output_files.append(converted_path)
            except Exception as e:
                logger.error(f"Failed to convert {input_file}: {e}")
                continue
        
        logger.info(f"Batch conversion completed: {len(output_files)}/{len(input_files)} files")
        return output_files
