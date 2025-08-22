"""
Training Module for Voice Conversion Model
Handles model training, validation, and checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
import logging
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import wandb
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class VoiceConversionDataset(Dataset):
    """Dataset for voice conversion training"""
    
    def __init__(self, audio_files: List[str], audio_processor, config: Dict, 
                 target_speaker_id: int = 0, augment: bool = True):
        self.audio_files = audio_files
        self.audio_processor = audio_processor
        self.config = config
        self.target_speaker_id = target_speaker_id
        self.augment = augment
        
        # Preprocess all audio files
        self.processed_data = []
        self._preprocess_all_files()
    
    def _preprocess_all_files(self):
        """Preprocess all audio files and store in memory"""
        logger.info("Preprocessing audio files for training...")
        
        for file_path in tqdm(self.audio_files, desc="Preprocessing"):
            try:
                processed = self.audio_processor.preprocess_audio(file_path, augment=self.augment)
                self.processed_data.append(processed)
            except Exception as e:
                logger.warning(f"Failed to preprocess {file_path}: {e}")
                continue
        
        logger.info(f"Preprocessing completed: {len(self.processed_data)} files")
    
    def __len__(self):
        return len(self.processed_data)
    
    def __getitem__(self, idx):
        data = self.processed_data[idx]
        
        # Get mel spectrogram
        mel_spec = torch.FloatTensor(data['mel_spectrogram'])
        
        # Create target speaker ID
        speaker_id = torch.LongTensor([self.target_speaker_id])
        
        # For training, we use the same mel as both input and target (identity mapping)
        # This helps the model learn to preserve content while changing voice
        return {
            'mel_input': mel_spec,
            'mel_target': mel_spec,
            'speaker_id': speaker_id,
            'file_path': data['file_path']
        }

class VoiceConversionTrainer:
    """Trainer class for voice conversion model"""
    
    def __init__(self, model: nn.Module, config: Dict, 
                 train_loader: DataLoader, val_loader: DataLoader,
                 device: torch.device):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Training parameters
        self.learning_rate = config['training']['learning_rate']
        self.epochs = config['training']['epochs']
        self.warmup_steps = config['training']['warmup_steps']
        self.gradient_accumulation_steps = config['training']['gradient_accumulation_steps']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.weight_decay = config['training']['weight_decay']
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Cosine annealing scheduler with warmup
        self.scheduler = self._create_scheduler()
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Initialize wandb if available
        self.use_wandb = self._init_wandb()
        
        logger.info("Trainer initialized successfully")
    
    def _create_scheduler(self):
        """Create learning rate scheduler with warmup"""
        def lr_lambda(step):
            if step < self.warmup_steps:
                return float(step) / float(max(1, self.warmup_steps))
            return max(0.0, 0.5 * (1.0 + np.cos(np.pi * (step - self.warmup_steps) / 
                                                 (self.epochs * len(self.train_loader) - self.warmup_steps))))
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _init_wandb(self) -> bool:
        """Initialize wandb for experiment tracking"""
        try:
            wandb.init(
                project="kishore-kumar-voice-conversion",
                config=self.config,
                name=f"voice_conversion_{self.config['model']['name']}"
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            return False
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            mel_input = batch['mel_input'].to(self.device)
            mel_target = batch['mel_target'].to(self.device)
            speaker_id = batch['speaker_id'].to(self.device)
            
            # Forward pass
            mel_output = self.model(mel_input, speaker_id)
            
            # Calculate loss
            loss = self.criterion(mel_output, mel_target)
            
            # Backward pass
            loss = loss / self.gradient_accumulation_steps
            loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
            
            # Update progress bar
            total_loss += loss.item() * self.gradient_accumulation_steps
            avg_loss = total_loss / (batch_idx + 1)
            
            progress_bar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'LR': f'{self.scheduler.get_last_lr()[0]:.6f}'
            })
            
            # Log to wandb
            if self.use_wandb and (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                wandb.log({
                    'train_loss': loss.item() * self.gradient_accumulation_steps,
                    'learning_rate': self.scheduler.get_last_lr()[0],
                    'global_step': self.global_step
                })
        
        return {'train_loss': total_loss / num_batches}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                mel_input = batch['mel_input'].to(self.device)
                mel_target = batch['mel_target'].to(self.device)
                speaker_id = batch['speaker_id'].to(self.device)
                
                # Forward pass
                mel_output = self.model(mel_input, speaker_id)
                
                # Calculate loss
                loss = self.criterion(mel_output, mel_target)
                total_loss += loss.item()
        
        val_loss = total_loss / num_batches
        
        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'val_loss': val_loss,
                'epoch': self.current_epoch
            })
        
        return {'val_loss': val_loss}
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint_dir = Path(self.config['model']['checkpoint_path'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save latest checkpoint
        latest_path = checkpoint_dir / 'latest_checkpoint.pt'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint if this is the best so far
        if is_best:
            best_path = checkpoint_dir / 'best_checkpoint.pt'
            torch.save(checkpoint, best_path)
            logger.info(f"New best model saved with validation loss: {self.best_val_loss:.4f}")
        
        logger.info(f"Checkpoint saved to {latest_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
        logger.info(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")
    
    def train(self, resume_from: Optional[str] = None):
        """Main training loop"""
        if resume_from:
            self.load_checkpoint(resume_from)
        
        logger.info("Starting training...")
        
        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate()
            
            # Log metrics
            logger.info(f"Epoch {epoch + 1}/{self.epochs}")
            logger.info(f"Train Loss: {train_metrics['train_loss']:.4f}")
            logger.info(f"Val Loss: {val_metrics['val_loss']:.4f}")
            
            # Check if this is the best model
            is_best = val_metrics['val_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['val_loss']
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_metrics['train_loss'],
                    'val_loss': val_metrics['val_loss'],
                    'best_val_loss': self.best_val_loss
                })
        
        logger.info("Training completed!")
        
        # Save final model
        final_model_path = Path(self.config['model']['model_path'])
        final_model_path.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.model.state_dict(), final_model_path / 'final_model.pt')
        logger.info(f"Final model saved to {final_model_path / 'final_model.pt'}")
        
        if self.use_wandb:
            wandb.finish()

class TrainingManager:
    """Manager class for training setup and execution"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Using device: {self.device}")
        
        # Create directories
        self._create_directories()
        
        # Initialize components
        self._init_components()
    
    def _create_directories(self):
        """Create necessary directories"""
        directories = [
            self.config['model']['checkpoint_path'],
            self.config['model']['model_path'],
            self.config['paths']['processed_data'],
            self.config['paths']['logs'],
            self.config['paths']['outputs'],
            self.config['paths']['temp']
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def _init_components(self):
        """Initialize training components"""
        # Initialize audio processor
        from .audio_processor import AudioProcessor
        self.audio_processor = AudioProcessor(self.config)
        
        # Initialize model
        from .voice_converter import VoiceConverter
        self.model = VoiceConverter(self.config).to(self.device)
        
        # Get audio files
        audio_dir = Path(self.config['paths']['audio_files'])
        audio_files = list(audio_dir.glob('*.mp3'))
        
        if not audio_files:
            raise ValueError(f"No audio files found in {audio_dir}")
        
        logger.info(f"Found {len(audio_files)} audio files")
        
        # Split data
        train_files, val_files, test_files = self._split_data(audio_files)
        
        # Create datasets
        self.train_dataset = VoiceConversionDataset(
            train_files, self.audio_processor, self.config, augment=True
        )
        self.val_dataset = VoiceConversionDataset(
            val_files, self.audio_processor, self.config, augment=False
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        logger.info(f"Training samples: {len(self.train_dataset)}")
        logger.info(f"Validation samples: {len(self.val_dataset)}")
    
    def _split_data(self, audio_files: List[Path]) -> Tuple[List[Path], List[Path], List[Path]]:
        """Split data into train/val/test sets"""
        np.random.shuffle(audio_files)
        
        n_files = len(audio_files)
        train_split = self.config['data']['train_split']
        val_split = self.config['data']['val_split']
        
        n_train = int(n_files * train_split)
        n_val = int(n_files * val_split)
        
        train_files = audio_files[:n_train]
        val_files = audio_files[n_train:n_train + n_val]
        test_files = audio_files[n_train + n_val:]
        
        return train_files, val_files, test_files
    
    def start_training(self, resume_from: Optional[str] = None):
        """Start the training process"""
        # Initialize trainer
        trainer = VoiceConversionTrainer(
            self.model, self.config, self.train_loader, self.val_loader, self.device
        )
        
        # Start training
        trainer.train(resume_from=resume_from)
    
    def get_model_summary(self) -> str:
        """Get model summary"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        summary = f"""
        Model Summary:
        ==============
        Total Parameters: {total_params:,}
        Trainable Parameters: {trainable_params:,}
        Model Architecture: {self.config['model']['architecture']}
        Device: {self.device}
        """
        
        return summary
