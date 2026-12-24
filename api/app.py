"""
FastAPI Backend for Semantic Sonifier Web Interface
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from threading import Lock
import sys
import pydantic
import uuid
from pathlib import Path
import numpy as np


from src.utils.logging import logger, setup_logging

# Setup logging
setup_logging()

app = FastAPI(
    title="Semantic Sonifier API",
    description="AI system that converts images to music",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create directories
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs/web_audio")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

vision_lock = Lock()

class SonifierService:
    def __init__(self):
        self.sonifier = None
    
    def get_sonifier(self):
        if self.sonifier is None:
            from src.models.sonifier import SemanticSonifier
            self.sonifier = SemanticSonifier()
            self.sonifier.initialize()
        return self.sonifier
    
    async def process_image(self, image_file: UploadFile, duration: int = 10):
        image_path = None
        try:
            # Generate unique filename
            file_id = str(uuid.uuid4())
            image_path = UPLOAD_DIR / f"{file_id}.img"
            audio_path = OUTPUT_DIR / f"{file_id}_generated.wav"
            
            # Save uploaded file
            with open(image_path, "wb") as buffer:
                content = await image_file.read(32 * 1024 * 1024 + 1)
                if len(content) > 32 * 1024 * 1024:
                    raise HTTPException(413, "Maximum upload is 32 MiB")
                buffer.write(content)
            
            logger.info("Processing image")
            
            # Process with semantic sonifier
            from starlette.concurrency import run_in_threadpool
            def process():
                with vision_lock:
                    return self.get_sonifier().process_image(str(image_path), duration)
            result = await run_in_threadpool(process)
            
            # Save audio file
            import scipy.io.wavfile as wavfile
            audio_normalized = result['audio_array'] / np.max(np.abs(result['audio_array']))
            wavfile.write(audio_path, result['sample_rate'], audio_normalized)
            
            
            return {
                "success": True,
                "caption": result['caption'],
                "mood": result['primary_mood'],
                "prompt": result['prompt_used'],
                "duration": result['duration_seconds'],
                "audio_file": audio_path.name,
                "file_id": file_id
            }
            
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Processing failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Processing failed") from None
        finally:
            if image_path:
                image_path.unlink(missing_ok=True)
            await image_file.close()

# Global service instance
sonifier_service = SonifierService()

@app.get("/")
async def root():
    return {
        "message": "Semantic Sonifier API",
        "version": "1.0.0"
    }

@app.post("/process")
async def process_image(
    image: UploadFile = File(...),
    duration: int = 10
):
    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    if image.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"File type {image.content_type} not supported. Use JPEG or PNG."
        )
    
    if duration < 1 or duration > 30:
        raise HTTPException(
            status_code=400,
            detail="Duration must be between 1 and 30 seconds"
        )
    
    return await sonifier_service.process_image(image, duration)

@app.get("/audio/{file_id}")
async def get_audio(file_id: str):
    audio_path = OUTPUT_DIR / f"{file_id}_generated.wav"
    
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    return FileResponse(
        path=audio_path,
        media_type='audio/wav',
        filename=f"sonified_{file_id}.wav"
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "semantic_sonifier"}

# Keep the original service usable with legacy Python and Pydantic installs.
if sys.version_info >= (3, 10) and tuple(map(int, pydantic.VERSION.split(".")[:2])) >= (2, 10):
    from src.api.v2 import router
    app.include_router(router)
