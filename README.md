# 🎵 Kishore Kumar Voice Conversion Model

A state-of-the-art AI-powered voice conversion system that transforms any Hindi song into the legendary voice of Kishore Kumar. This project uses advanced transformer-based architecture to learn Kishore Kumar's unique vocal characteristics and apply them to new songs while preserving the original melody, rhythm, and emotional content.

## 🌟 Features

- **Voice Cloning**: Convert any Hindi song to Kishore Kumar's voice
- **High Quality**: Professional-grade audio processing with quality enhancement
- **Preserve Content**: Maintains original melody, rhythm, and emotional expression
- **Batch Processing**: Convert multiple songs simultaneously
- **REST API**: Web service for easy integration
- **Real-time Processing**: Fast inference with optimized models
- **Scalable**: Designed to handle large datasets (currently 51 songs, expandable to 10k+)

## 🏗️ Architecture

The system consists of several key components:

### 1. **Audio Processor** (`src/audio_processor.py`)
- Audio loading and preprocessing
- Feature extraction (mel spectrograms, MFCC, pitch)
- Audio segmentation and augmentation
- Quality normalization and enhancement

### 2. **Voice Converter** (`src/voice_converter.py`)
- Transformer-based neural network architecture
- Multi-head attention mechanisms
- Speaker embedding system
- Mel spectrogram reconstruction

### 3. **Training Pipeline** (`src/trainer.py`)
- Automated training with validation
- Checkpoint management
- Experiment tracking with WandB
- Data augmentation and preprocessing

### 4. **Web API** (`src/api.py`)
- FastAPI-based REST service
- File upload/download
- Background job processing
- Real-time status monitoring

## 📁 Project Structure

```
hindi_song_model/
├── audio_files/                 # 51 Kishore Kumar songs (MP3)
├── src/                         # Source code
│   ├── __init__.py
│   ├── audio_processor.py      # Audio processing utilities
│   ├── voice_converter.py      # Core voice conversion model
│   ├── trainer.py              # Training pipeline
│   └── api.py                  # FastAPI web service
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── train.py                   # Training script
├── inference.py               # Inference script
├── README.md                  # This file
└── models/                    # Model checkpoints and final models
    ├── checkpoints/
    └── final_model/
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM
- 10GB+ free disk space

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd hindi_song_model
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "import torch, librosa, fastapi; print('All dependencies installed successfully!')"
   ```

### Configuration

The system uses `config.yaml` for configuration. Key parameters:

```yaml
# Audio Processing
audio:
  sample_rate: 22050          # Audio sample rate
  mel_channels: 80           # Mel spectrogram channels
  hop_length: 256            # STFT hop length

# Training
training:
  batch_size: 8              # Training batch size
  learning_rate: 0.0001      # Learning rate
  epochs: 1000               # Number of training epochs

# Model
model:
  architecture: "transformer_based"
  checkpoint_path: "models/checkpoints/"
  model_path: "models/final_model/"
```

## 🎯 Usage

### 1. Training the Model

**First-time training:**
```bash
python train.py
```

**Resume training from checkpoint:**
```bash
python train.py --resume models/checkpoints/latest_checkpoint.pt
```

**Validate configuration only:**
```bash
python train.py --validate-only
```

### 2. Converting Songs

**Single song conversion:**
```bash
python inference.py --input "input_song.mp3" --output "kishore_version.wav"
```

**Batch conversion:**
```bash
python inference.py --input "input_directory/" --output "output_directory/" --batch
```

**With quality analysis:**
```bash
python inference.py --input "song.mp3" --output "converted.wav" --analyze
```

### 3. Web API Service

**Start the API server:**
```bash
python -m src.api
```

**API Endpoints:**
- `POST /convert` - Convert single song
- `POST /batch-convert` - Convert multiple songs
- `GET /status/{job_id}` - Check conversion status
- `GET /download/{job_id}` - Download converted file
- `GET /model-info` - Get model information

## 🔧 Advanced Usage

### Custom Model Training

1. **Prepare your dataset**:
   - Place Kishore Kumar songs in `audio_files/`
   - Ensure consistent audio quality (22050Hz sample rate recommended)
   - Use MP3 format for best compatibility

2. **Adjust training parameters**:
   - Modify `config.yaml` for your hardware
   - Adjust batch size based on GPU memory
   - Tune learning rate and epochs

3. **Monitor training**:
   - Check `training.log` for progress
   - Use WandB for experiment tracking
   - Monitor validation loss for overfitting

### Quality Enhancement

The system includes several quality enhancement features:

- **Noise Reduction**: Spectral gating for background noise removal
- **Dynamic Range Compression**: Consistent audio levels
- **High-Frequency Enhancement**: Improved clarity and presence
- **Loudness Normalization**: Standardized audio levels

### Performance Optimization

- **GPU Acceleration**: Automatic CUDA detection and usage
- **Batch Processing**: Efficient handling of multiple files
- **Memory Management**: Optimized audio segmentation
- **Parallel Processing**: Multi-worker data loading

## 📊 Model Performance

### Training Metrics
- **Loss Function**: Mean Squared Error (MSE) on mel spectrograms
- **Optimizer**: AdamW with weight decay
- **Scheduler**: Cosine annealing with warmup
- **Regularization**: Dropout and gradient clipping

### Quality Metrics
- **Audio Fidelity**: High-quality mel spectrogram reconstruction
- **Voice Similarity**: Preserved Kishore Kumar characteristics
- **Content Preservation**: Maintained melody and rhythm
- **Processing Speed**: Real-time conversion capability

## 🚧 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `config.yaml`
   - Use smaller audio segments
   - Enable gradient accumulation

2. **Audio Loading Errors**
   - Check file format compatibility
   - Verify file integrity
   - Ensure sufficient disk space

3. **Training Divergence**
   - Reduce learning rate
   - Check data quality
   - Verify model architecture

4. **API Service Issues**
   - Check port availability
   - Verify model loading
   - Check file permissions

### Performance Tips

- **Use SSD storage** for faster I/O
- **Enable GPU acceleration** when available
- **Optimize batch size** for your hardware
- **Use audio preprocessing** for consistent quality

## 🔮 Future Enhancements

### Planned Features
- **Multi-speaker Support**: Convert to other legendary voices
- **Real-time Streaming**: Live voice conversion
- **Mobile App**: iOS/Android applications
- **Cloud Deployment**: Scalable cloud infrastructure
- **Advanced Vocoders**: HiFi-GAN, WaveNet integration

### Dataset Expansion
- **Current**: 51 Kishore Kumar songs
- **Target**: 10,000+ songs for enhanced quality
- **Diversity**: Various genres and styles
- **Quality**: High-fidelity recordings

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests and documentation
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Kishore Kumar**: The legendary voice that inspired this project
- **Research Community**: State-of-the-art voice conversion techniques
- **Open Source**: Libraries and frameworks that made this possible

## 📞 Support

For questions, issues, or contributions:

- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
- **Email**: [Your Email]
- **Documentation**: [Project Wiki]

---

**Note**: This is a research and educational project. Please respect copyright laws and obtain proper permissions for any commercial use of converted audio.

**Made with ❤️ for music lovers everywhere**
