"""
FastAPI Web Application for Voice Conversion Service
Provides REST API endpoints for converting Hindi songs to Kishore Kumar's voice
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import yaml
import asyncio
from datetime import datetime
import uuid

# Import our modules
from .voice_converter import VoiceConversionPipeline
from .audio_processor import AudioProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
def load_config():
    """Load configuration from YAML file"""
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    else:
        # Default configuration
        return {
            'model': {
                'name': 'kishore_kumar_voice_converter',
                'model_path': 'models/final_model/'
            },
            'audio': {
                'sample_rate': 22050
            },
            'paths': {
                'outputs': 'outputs/',
                'temp': 'temp/'
            }
        }

# Initialize FastAPI app
app = FastAPI(
    title="Kishore Kumar Voice Conversion API",
    description="Convert any Hindi song to Kishore Kumar's voice using AI",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load configuration
config = load_config()

# Initialize voice conversion pipeline
try:
    voice_pipeline = VoiceConversionPipeline(config)
    logger.info("Voice conversion pipeline initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize voice conversion pipeline: {e}")
    voice_pipeline = None

# Initialize audio processor
try:
    audio_processor = AudioProcessor(config)
    logger.info("Audio processor initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize audio processor: {e}")
    audio_processor = None

# Pydantic models for API
class ConversionRequest(BaseModel):
    target_speaker_id: int = 0  # 0 for Kishore Kumar
    enhance_quality: bool = True
    preserve_emotion: bool = True
    preserve_rhythm: bool = True

class ConversionResponse(BaseModel):
    job_id: str
    status: str
    message: str
    output_file: Optional[str] = None
    processing_time: Optional[float] = None

class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    message: str
    output_file: Optional[str] = None
    created_at: str
    updated_at: str

# In-memory job storage (in production, use Redis or database)
jobs = {}

# Background task for voice conversion
async def process_voice_conversion(job_id: str, input_file_path: str, 
                                 output_file_path: str, conversion_params: dict):
    """Background task for voice conversion"""
    try:
        jobs[job_id]['status'] = 'processing'
        jobs[job_id]['progress'] = 0.0
        jobs[job_id]['message'] = 'Starting voice conversion...'
        
        start_time = datetime.now()
        
        # Update progress
        jobs[job_id]['progress'] = 25.0
        jobs[job_id]['message'] = 'Loading and preprocessing audio...'
        
        # Convert voice
        converted_path = voice_pipeline.convert_song(
            input_file_path,
            output_file_path,
            target_speaker_id=conversion_params.get('target_speaker_id', 0),
            enhance_quality=conversion_params.get('enhance_quality', True)
        )
        
        # Update progress
        jobs[job_id]['progress'] = 75.0
        jobs[job_id]['message'] = 'Applying quality enhancement...'
        
        # Update progress
        jobs[job_id]['progress'] = 100.0
        jobs[job_id]['message'] = 'Conversion completed successfully!'
        jobs[job_id]['status'] = 'completed'
        jobs[job_id]['output_file'] = converted_path
        
        # Calculate processing time
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        jobs[job_id]['processing_time'] = processing_time
        
        logger.info(f"Job {job_id} completed successfully in {processing_time:.2f} seconds")
        
    except Exception as e:
        jobs[job_id]['status'] = 'failed'
        jobs[job_id]['message'] = f'Conversion failed: {str(e)}'
        logger.error(f"Job {job_id} failed: {e}")
    
    finally:
        jobs[job_id]['updated_at'] = datetime.now().isoformat()
        
        # Clean up temporary input file
        try:
            if os.path.exists(input_file_path):
                os.remove(input_file_path)
        except Exception as e:
            logger.warning(f"Failed to clean up temporary file {input_file_path}: {e}")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Kishore Kumar Voice Conversion API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": voice_pipeline is not None
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": voice_pipeline is not None,
        "audio_processor_loaded": audio_processor is not None
    }

@app.post("/convert", response_model=ConversionResponse)
async def convert_voice(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_speaker_id: int = 0,
    enhance_quality: bool = True,
    preserve_emotion: bool = True,
    preserve_rhythm: bool = True
):
    """
    Convert uploaded audio file to Kishore Kumar's voice
    
    Args:
        file: Audio file to convert (MP3, WAV, etc.)
        target_speaker_id: Target speaker ID (0 for Kishore Kumar)
        enhance_quality: Whether to enhance audio quality
        preserve_emotion: Whether to preserve emotional content
        preserve_rhythm: Whether to preserve rhythm and timing
    """
    if voice_pipeline is None:
        raise HTTPException(status_code=503, detail="Voice conversion service not available")
    
    # Validate file type
    allowed_extensions = {'.mp3', '.wav', '.flac', '.m4a', '.ogg'}
    file_extension = Path(file.filename).suffix.lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Create temporary file for input
    temp_dir = Path(config['paths']['temp'])
    temp_dir.mkdir(exist_ok=True)
    
    input_file_path = temp_dir / f"input_{job_id}{file_extension}"
    
    try:
        # Save uploaded file
        with open(input_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Create output file path
        output_dir = Path(config['paths']['outputs'])
        output_dir.mkdir(exist_ok=True)
        
        output_filename = f"converted_{Path(file.filename).stem}_{job_id}.wav"
        output_file_path = output_dir / output_filename
        
        # Store job information
        jobs[job_id] = {
            'job_id': job_id,
            'status': 'queued',
            'progress': 0.0,
            'message': 'Job queued for processing',
            'output_file': None,
            'processing_time': None,
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat()
        }
        
        # Start background conversion task
        conversion_params = {
            'target_speaker_id': target_speaker_id,
            'enhance_quality': enhance_quality,
            'preserve_emotion': preserve_emotion,
            'preserve_rhythm': preserve_rhythm
        }
        
        background_tasks.add_task(
            process_voice_conversion,
            job_id,
            str(input_file_path),
            str(output_file_path),
            conversion_params
        )
        
        logger.info(f"Job {job_id} queued for voice conversion")
        
        return ConversionResponse(
            job_id=job_id,
            status='queued',
            message='Voice conversion job queued successfully',
            output_file=None,
            processing_time=None
        )
        
    except Exception as e:
        # Clean up on error
        if input_file_path.exists():
            input_file_path.unlink()
        
        logger.error(f"Failed to process upload: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process upload: {str(e)}")

@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Get the status of a conversion job"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobStatus(**jobs[job_id])

@app.get("/download/{job_id}")
async def download_converted_file(job_id: str):
    """Download the converted audio file"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job['status'] != 'completed':
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    if not job['output_file'] or not os.path.exists(job['output_file']):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    # Return the file for download
    return FileResponse(
        job['output_file'],
        media_type='audio/wav',
        filename=f"kishore_kumar_{Path(job['output_file']).name}"
    )

@app.get("/jobs")
async def list_jobs(limit: int = 10, offset: int = 0):
    """List recent conversion jobs"""
    job_list = list(jobs.values())
    job_list.sort(key=lambda x: x['created_at'], reverse=True)
    
    return {
        'jobs': job_list[offset:offset + limit],
        'total': len(job_list),
        'limit': limit,
        'offset': offset
    }

@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a conversion job and its files"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    # Delete output file if it exists
    if job['output_file'] and os.path.exists(job['output_file']):
        try:
            os.remove(job['output_file'])
        except Exception as e:
            logger.warning(f"Failed to delete output file: {e}")
    
    # Remove job from memory
    del jobs[job_id]
    
    return {"message": f"Job {job_id} deleted successfully"}

@app.post("/batch-convert")
async def batch_convert(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    target_speaker_id: int = 0,
    enhance_quality: bool = True
):
    """Convert multiple audio files in batch"""
    if voice_pipeline is None:
        raise HTTPException(status_code=503, detail="Voice conversion service not available")
    
    if len(files) > 10:  # Limit batch size
        raise HTTPException(status_code=400, detail="Maximum 10 files allowed per batch")
    
    job_ids = []
    
    for file in files:
        # Create a temporary conversion request for each file
        job_id = str(uuid.uuid4())
        
        # Save uploaded file
        temp_dir = Path(config['paths']['temp'])
        temp_dir.mkdir(exist_ok=True)
        
        file_extension = Path(file.filename).suffix.lower()
        input_file_path = temp_dir / f"batch_input_{job_id}{file_extension}"
        
        try:
            with open(input_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Create output file path
            output_dir = Path(config['paths']['outputs'])
            output_dir.mkdir(exist_ok=True)
            
            output_filename = f"batch_converted_{Path(file.filename).stem}_{job_id}.wav"
            output_file_path = output_dir / output_filename
            
            # Store job information
            jobs[job_id] = {
                'job_id': job_id,
                'status': 'queued',
                'progress': 0.0,
                'message': 'Batch job queued for processing',
                'output_file': None,
                'processing_time': None,
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }
            
            # Start background conversion task
            conversion_params = {
                'target_speaker_id': target_speaker_id,
                'enhance_quality': enhance_quality
            }
            
            background_tasks.add_task(
                process_voice_conversion,
                job_id,
                str(input_file_path),
                str(output_file_path),
                conversion_params
            )
            
            job_ids.append(job_id)
            
        except Exception as e:
            logger.error(f"Failed to process batch file {file.filename}: {e}")
            if input_file_path.exists():
                input_file_path.unlink()
    
    return {
        "message": f"Batch conversion started for {len(job_ids)} files",
        "job_ids": job_ids,
        "total_files": len(files),
        "successful_uploads": len(job_ids)
    }

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    if voice_pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        model_summary = voice_pipeline.model.get_model_summary()
        return {
            "model_name": config['model']['name'],
            "architecture": "Transformer-based Voice Converter",
            "target_speaker": "Kishore Kumar",
            "model_summary": model_summary,
            "audio_config": config['audio'],
            "loaded_at": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail="Failed to get model information")

if __name__ == "__main__":
    # Run the FastAPI application
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
