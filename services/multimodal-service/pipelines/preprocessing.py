"""
Preprocessing pipelines for multimodal content
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import librosa
import torch
import torchvision.transforms as transforms
from typing import Tuple, Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """Image preprocessing pipeline"""
    
    def __init__(self):
        # Standard transforms for different models
        self.clip_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.vit_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def preprocess_for_clip(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for CLIP model"""
        return self.clip_transform(image)
    
    def preprocess_for_vit(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for Vision Transformer"""
        return self.vit_transform(image)
    
    def enhance_image(self, image: Image.Image, 
                     brightness: float = 1.0,
                     contrast: float = 1.0,
                     saturation: float = 1.0,
                     sharpness: float = 1.0) -> Image.Image:
        """Enhance image quality"""
        try:
            if brightness != 1.0:
                enhancer = ImageEnhance.Brightness(image)
                image = enhancer.enhance(brightness)
            
            if contrast != 1.0:
                enhancer = ImageEnhance.Contrast(image)
                image = enhancer.enhance(contrast)
            
            if saturation != 1.0:
                enhancer = ImageEnhance.Color(image)
                image = enhancer.enhance(saturation)
            
            if sharpness != 1.0:
                enhancer = ImageEnhance.Sharpness(image)
                image = enhancer.enhance(sharpness)
            
            return image
        except Exception as e:
            logger.error(f"Error enhancing image: {str(e)}")
            return image
    
    def resize_image(self, image: Image.Image, 
                    target_size: Tuple[int, int],
                    maintain_aspect_ratio: bool = True) -> Image.Image:
        """Resize image with optional aspect ratio preservation"""
        try:
            if maintain_aspect_ratio:
                image.thumbnail(target_size, Image.Resampling.LANCZOS)
                # Create new image with target size and paste resized image
                new_image = Image.new('RGB', target_size, (255, 255, 255))
                paste_x = (target_size[0] - image.width) // 2
                paste_y = (target_size[1] - image.height) // 2
                new_image.paste(image, (paste_x, paste_y))
                return new_image
            else:
                return image.resize(target_size, Image.Resampling.LANCZOS)
        except Exception as e:
            logger.error(f"Error resizing image: {str(e)}")
            return image
class AudioPreprocessor:
    """Audio preprocessing pipeline"""
    
    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr
    
    def load_and_preprocess(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load and preprocess audio file"""
        try:
            # Load audio with target sample rate
            audio, sr = librosa.load(audio_path, sr=self.target_sr)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio: {str(e)}")
            return np.array([]), self.target_sr
    
    def remove_silence(self, audio: np.ndarray, sr: int, 
                      top_db: int = 20) -> np.ndarray:
        """Remove silence from audio"""
        try:
            # Trim silence
            audio_trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
            return audio_trimmed
        except Exception as e:
            logger.error(f"Error removing silence: {str(e)}")
            return audio
    
    def normalize_volume(self, audio: np.ndarray, 
                        target_db: float = -20.0) -> np.ndarray:
        """Normalize audio volume to target dB"""
        try:
            # Calculate current RMS
            rms = np.sqrt(np.mean(audio**2))
            if rms > 0:
                # Convert target dB to linear scale
                target_rms = 10**(target_db/20)
                # Scale audio
                audio = audio * (target_rms / rms)
            return audio
        except Exception as e:
            logger.error(f"Error normalizing volume: {str(e)}")
            return audio
    
    def apply_noise_reduction(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply basic noise reduction"""
        try:
            # Simple spectral gating
            stft = librosa.stft(audio)
            magnitude = np.abs(stft)
            
            # Estimate noise floor
            noise_floor = np.percentile(magnitude, 10)
            
            # Apply gating
            mask = magnitude > (noise_floor * 2)
            stft_clean = stft * mask
            
            # Convert back to time domain
            audio_clean = librosa.istft(stft_clean)
            return audio_clean
        except Exception as e:
            logger.error(f"Error applying noise reduction: {str(e)}")
            return audio

class VideoPreprocessor:
    """Video preprocessing pipeline"""
    
    def __init__(self):
        self.supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    def extract_frames(self, video_path: str, 
                      num_frames: int = 10,
                      method: str = 'uniform') -> list:
        """Extract frames from video"""
        try:
            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if method == 'uniform':
                # Extract frames uniformly distributed
                frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
            elif method == 'keyframes':
                # Extract key frames (simplified - would need more sophisticated detection)
                frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
            else:
                frame_indices = range(0, min(num_frames, frame_count))
            
            frames = []
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append({
                        'frame': frame_rgb,
                        'timestamp': frame_idx / cap.get(cv2.CAP_PROP_FPS),
                        'frame_index': frame_idx
                    })
            
            cap.release()
            return frames
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            return []
    
    def resize_frame(self, frame: np.ndarray, 
                    target_size: Tuple[int, int]) -> np.ndarray:
        """Resize video frame"""
        try:
            return cv2.resize(frame, target_size)
        except Exception as e:
            logger.error(f"Error resizing frame: {str(e)}")
            return frame
    
    def get_video_info(self, video_path: str) -> Dict[str, Any]:
        """Get video metadata"""
        try:
            cap = cv2.VideoCapture(video_path)
            
            info = {
                'fps': cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            }
            
            cap.release()
            return info
        except Exception as e:
            logger.error(f"Error getting video info: {str(e)}")
            return {}

class TextPreprocessor:
    """Text preprocessing pipeline"""
    
    def __init__(self):
        self.max_length = 512  # Default max length for transformers
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        try:
            # Remove extra whitespace
            text = ' '.join(text.split())
            
            # Remove special characters (optional)
            # text = re.sub(r'[^\w\s]', '', text)
            
            return text.strip()
        except Exception as e:
            logger.error(f"Error cleaning text: {str(e)}")
            return text
    
    def truncate_text(self, text: str, max_length: Optional[int] = None) -> str:
        """Truncate text to maximum length"""
        max_len = max_length or self.max_length
        if len(text) <= max_len:
            return text
        return text[:max_len].rsplit(' ', 1)[0] + '...'
    
    def split_into_chunks(self, text: str, 
                         chunk_size: int = 512,
                         overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        try:
            words = text.split()
            chunks = []
            
            for i in range(0, len(words), chunk_size - overlap):
                chunk_words = words[i:i + chunk_size]
                chunk = ' '.join(chunk_words)
                chunks.append(chunk)
                
                if i + chunk_size >= len(words):
                    break
            
            return chunks
        except Exception as e:
            logger.error(f"Error splitting text: {str(e)}")
            return [text]