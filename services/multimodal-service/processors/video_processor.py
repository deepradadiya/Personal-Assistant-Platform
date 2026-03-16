import cv2
import torch
import numpy as np
from PIL import Image
import os
import tempfile
from .image_processor import ImageProcessor
from .audio_processor import AudioProcessor

class VideoProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.image_processor = ImageProcessor()
        self.audio_processor = AudioProcessor()
        
    async def process(self, file_path: str, task: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if task == "extract_features" or task == "embeddings":
            return await self._extract_embeddings(file_path)
        elif task == "summarize":
            return await self._summarize_video(file_path)
        elif task == "analyze":
            return await self._analyze_video(file_path)
        elif task == "extract_frames":
            return await self._extract_key_frames(file_path)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _extract_embeddings(self, file_path: str):
        # Extract key frames and get their embeddings
        frames = await self._extract_key_frames(file_path, max_frames=5)
        
        frame_embeddings = []
        for frame_data in frames["output"]["frames"]:
            # Save frame temporarily
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                frame_image = Image.fromarray(frame_data["frame"])
                frame_image.save(tmp_file.name)
                
                # Get embeddings for this frame
                result = await self.image_processor._extract_embeddings(frame_image)
                frame_embeddings.append(result["embeddings"])
                
                # Clean up
                os.unlink(tmp_file.name)
        
        # Average embeddings across frames
        if frame_embeddings:
            avg_embeddings = np.mean(frame_embeddings, axis=0).tolist()
        else:
            avg_embeddings = []
        
        return {
            "output": {
                "embeddings_shape": len(avg_embeddings),
                "frames_processed": len(frame_embeddings),
                "model": "CLIP ViT-B/32 (averaged across frames)"
            },
            "embeddings": avg_embeddings
        }
    
    async def _extract_key_frames(self, file_path: str, max_frames: int = 10):
        cap = cv2.VideoCapture(file_path)
        
        if not cap.isOpened():
            raise ValueError("Could not open video file")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        # Extract frames at regular intervals
        frame_indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)
        
        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = frame_idx / fps if fps > 0 else 0
                
                frames.append({
                    "frame_index": int(frame_idx),
                    "timestamp": timestamp,
                    "frame": frame_rgb  # This would normally be saved as file
                })
        
        cap.release()
        
        return {
            "output": {
                "total_frames": total_frames,
                "duration": duration,
                "fps": fps,
                "extracted_frames": len(frames),
                "frames": frames
            }
        }
    
    async def _summarize_video(self, file_path: str):
        # Extract key frames
        frames_result = await self._extract_key_frames(file_path, max_frames=3)
        
        # Get captions for key frames
        frame_captions = []
        for frame_data in frames_result["output"]["frames"]:
            frame_image = Image.fromarray(frame_data["frame"])
            caption_result = await self.image_processor._generate_caption(frame_image)
            frame_captions.append({
                "timestamp": frame_data["timestamp"],
                "caption": caption_result["output"]["caption"]
            })
        
        # Try to extract audio and transcribe (simplified)
        audio_transcription = "Audio transcription not available"
        try:
            # In a real implementation, you'd extract audio track first
            # audio_transcription = await self._extract_and_transcribe_audio(file_path)
            pass
        except:
            pass
        
        return {
            "output": {
                "duration": frames_result["output"]["duration"],
                "key_moments": frame_captions,
                "audio_transcription": audio_transcription,
                "summary": f"Video of {frames_result['output']['duration']:.1f} seconds with {len(frame_captions)} key moments",
                "model": "BLIP + Frame Analysis"
            }
        }
    
    async def _analyze_video(self, file_path: str):
        # Get basic video info
        cap = cv2.VideoCapture(file_path)
        
        if not cap.isOpened():
            raise ValueError("Could not open video file")
        
        # Video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        # Get embeddings and summary
        embeddings_result = await self._extract_embeddings(file_path)
        summary_result = await self._summarize_video(file_path)
        
        return {
            "output": {
                "dimensions": {"width": width, "height": height},
                "duration": duration,
                "fps": fps,
                "total_frames": total_frames,
                "key_moments": summary_result["output"]["key_moments"],
                "has_embeddings": True,
                "file_size_mb": os.path.getsize(file_path) / (1024 * 1024)
            },
            "embeddings": embeddings_result["embeddings"]
        }