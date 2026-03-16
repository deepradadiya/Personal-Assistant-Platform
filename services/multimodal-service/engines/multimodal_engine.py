"""
Comprehensive Multimodal AI Engine
Integrates CLIP, Whisper, Vision Transformer, and SentenceTransformer
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple
import logging
from PIL import Image
import cv2
import librosa
import whisper
from sentence_transformers import SentenceTransformer
from transformers import (
    CLIPProcessor, CLIPModel,
    ViTImageProcessor, ViTModel,
    pipeline
)
import io
import base64
from pathlib import Path
import asyncio
import time

logger = logging.getLogger(__name__)

class MultimodalAIEngine:
    """
    Comprehensive multimodal AI engine that processes images, video, audio, and text
    using state-of-the-art models like CLIP, Whisper, ViT, and SentenceTransformer
    """
    
    def __init__(self, device: str = "auto"):
        self.device = self._get_device(device)
        self.models = {}
        self.processors = {}
        self._initialize_models()
        
    def _get_device(self, device: str) -> str:
        """Determine the best device to use"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _initialize_models(self):
        """Initialize all multimodal models"""
        logger.info(f"Initializing multimodal models on device: {self.device}")
        
        try:
            # CLIP for image-text understanding
            self.models['clip'] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processors['clip'] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.models['clip'].to(self.device)
            
            # Vision Transformer for image features
            self.models['vit'] = ViTModel.from_pretrained("google/vit-base-patch16-224")
            self.processors['vit'] = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
            self.models['vit'].to(self.device)
            
            # Whisper for speech recognition
            self.models['whisper'] = whisper.load_model("base")
            
            # SentenceTransformer for text embeddings
            self.models['sentence_transformer'] = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Additional models for specific tasks
            self.models['image_captioning'] = pipeline(
                "image-text-to-text", 
                model="Salesforce/blip-image-captioning-base",
                device=0 if self.device == "cuda" else -1
            )
            
            self.models['object_detection'] = pipeline(
                "object-detection",
                model="facebook/detr-resnet-50",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("All models initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing models: {str(e)}")
            raise
    
    async def process_image(self, image_path: str, task: str = "comprehensive") -> Dict[str, Any]:
        """
        Process image with comprehensive analysis
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            results = {
                "content_type": "image",
                "task": task,
                "analysis": {},
                "embeddings": {},
                "metadata": {
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode
                }
            }
            
            if task in ["comprehensive", "embeddings", "clip"]:
                # CLIP embeddings and image-text understanding
                clip_results = await self._process_with_clip(image)
                results["embeddings"]["clip"] = clip_results["embeddings"]
                results["analysis"]["clip_features"] = clip_results["features"]
            
            if task in ["comprehensive", "features", "vit"]:
                # Vision Transformer features
                vit_results = await self._process_with_vit(image)
                results["embeddings"]["vit"] = vit_results["embeddings"]
                results["analysis"]["vit_features"] = vit_results["features"]
            
            if task in ["comprehensive", "caption", "description"]:
                # Image captioning
                caption_results = await self._generate_image_caption(image)
                results["analysis"]["caption"] = caption_results["caption"]
                results["analysis"]["description"] = caption_results["description"]
            
            if task in ["comprehensive", "objects", "detection"]:
                # Object detection
                detection_results = await self._detect_objects(image)
                results["analysis"]["objects"] = detection_results["objects"]
                results["analysis"]["object_count"] = len(detection_results["objects"])
            
            if task in ["comprehensive", "scene", "understanding"]:
                # Scene understanding
                scene_results = await self._understand_scene(image)
                results["analysis"]["scene"] = scene_results
            
            # Generate summary
            results["summary"] = self._generate_image_summary(results["analysis"])
            
            # Extract detected concepts
            results["detected_concepts"] = self._extract_image_concepts(results["analysis"])
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            raise
    
    async def process_video(self, video_path: str, task: str = "comprehensive") -> Dict[str, Any]:
        """
        Process video with frame extraction and analysis
        """
        try:
            results = {
                "content_type": "video",
                "task": task,
                "analysis": {},
                "embeddings": {},
                "metadata": {}
            }
            
            # Extract video metadata
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            results["metadata"] = {
                "fps": fps,
                "frame_count": frame_count,
                "duration_seconds": duration,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            }
            
            # Extract key frames
            key_frames = await self._extract_key_frames(video_path, num_frames=10)
            results["analysis"]["key_frames"] = len(key_frames)
            
            # Process each key frame
            frame_analyses = []
            frame_embeddings = []
            
            for i, frame in enumerate(key_frames):
                frame_result = await self._process_video_frame(frame, i)
                frame_analyses.append(frame_result["analysis"])
                if "embeddings" in frame_result:
                    frame_embeddings.append(frame_result["embeddings"])
            
            results["analysis"]["frames"] = frame_analyses
            results["embeddings"]["frames"] = frame_embeddings
            
            # Aggregate frame analysis
            results["analysis"]["aggregated"] = self._aggregate_frame_analysis(frame_analyses)
            
            # Generate video summary
            results["summary"] = self._generate_video_summary(results["analysis"], results["metadata"])
            
            # Extract detected concepts
            results["detected_concepts"] = self._extract_video_concepts(results["analysis"])
            
            cap.release()
            return results
            
        except Exception as e:
            logger.error(f"Error processing video: {str(e)}")
            raise
    
    async def process_audio(self, audio_path: str, task: str = "comprehensive") -> Dict[str, Any]:
        """
        Process audio with Whisper transcription and analysis
        """
        try:
            results = {
                "content_type": "audio",
                "task": task,
                "analysis": {},
                "embeddings": {},
                "metadata": {}
            }
            
            # Load audio file
            audio_data, sample_rate = librosa.load(audio_path, sr=None)
            duration = len(audio_data) / sample_rate
            
            results["metadata"] = {
                "duration_seconds": duration,
                "sample_rate": sample_rate,
                "channels": 1 if len(audio_data.shape) == 1 else audio_data.shape[1]
            }
            
            if task in ["comprehensive", "transcribe", "speech"]:
                # Whisper transcription
                transcription_results = await self._transcribe_with_whisper(audio_path)
                results["analysis"]["transcription"] = transcription_results["text"]
                results["analysis"]["language"] = transcription_results["language"]
                results["analysis"]["segments"] = transcription_results["segments"]
            
            if task in ["comprehensive", "features", "embeddings"]:
                # Audio feature extraction
                audio_features = await self._extract_audio_features(audio_data, sample_rate)
                results["embeddings"]["audio_features"] = audio_features["features"]
                results["analysis"]["audio_properties"] = audio_features["properties"]
            
            if task in ["comprehensive", "classification"]:
                # Audio classification
                classification_results = await self._classify_audio(audio_data, sample_rate)
                results["analysis"]["classification"] = classification_results
            
            # Generate text embeddings from transcription if available
            if "transcription" in results["analysis"]:
                text_embeddings = await self._generate_text_embeddings(results["analysis"]["transcription"])
                results["embeddings"]["text"] = text_embeddings
            
            # Generate summary
            results["summary"] = self._generate_audio_summary(results["analysis"], results["metadata"])
            
            # Extract detected concepts
            results["detected_concepts"] = self._extract_audio_concepts(results["analysis"])
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing audio: {str(e)}")
            raise
    
    async def process_text(self, text: str, task: str = "comprehensive") -> Dict[str, Any]:
        """
        Process text with SentenceTransformer and analysis
        """
        try:
            results = {
                "content_type": "text",
                "task": task,
                "analysis": {},
                "embeddings": {},
                "metadata": {
                    "length": len(text),
                    "word_count": len(text.split()),
                    "character_count": len(text)
                }
            }
            
            if task in ["comprehensive", "embeddings", "features"]:
                # Generate text embeddings
                text_embeddings = await self._generate_text_embeddings(text)
                results["embeddings"]["sentence_transformer"] = text_embeddings
            
            if task in ["comprehensive", "analysis"]:
                # Text analysis
                text_analysis = await self._analyze_text(text)
                results["analysis"] = text_analysis
            
            if task in ["comprehensive", "summarize"]:
                # Text summarization (if text is long enough)
                if len(text.split()) > 50:
                    summary_results = await self._summarize_text(text)
                    results["analysis"]["summary"] = summary_results["summary"]
                    results["analysis"]["key_points"] = summary_results["key_points"]
            
            # Generate summary
            results["summary"] = self._generate_text_summary(results["analysis"], text)
            
            # Extract detected concepts
            results["detected_concepts"] = self._extract_text_concepts(text, results["analysis"])
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing text: {str(e)}")
            raise
    
    # Helper methods for specific model processing
    
    async def _process_with_clip(self, image: Image.Image) -> Dict[str, Any]:
        """Process image with CLIP model"""
        try:
            inputs = self.processors['clip'](images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.models['clip'].get_image_features(**inputs)
                
            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return {
                "embeddings": image_features.cpu().numpy().tolist()[0],
                "features": {
                    "model": "clip-vit-base-patch32",
                    "embedding_dim": image_features.shape[-1]
                }
            }
        except Exception as e:
            logger.error(f"Error in CLIP processing: {str(e)}")
            raise
    
    async def _process_with_vit(self, image: Image.Image) -> Dict[str, Any]:
        """Process image with Vision Transformer"""
        try:
            inputs = self.processors['vit'](images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.models['vit'](**inputs)
                # Use the [CLS] token representation
                image_features = outputs.last_hidden_state[:, 0]
                
            return {
                "embeddings": image_features.cpu().numpy().tolist()[0],
                "features": {
                    "model": "vit-base-patch16-224",
                    "embedding_dim": image_features.shape[-1],
                    "patch_size": 16
                }
            }
        except Exception as e:
            logger.error(f"Error in ViT processing: {str(e)}")
            raise
    
    async def _generate_image_caption(self, image: Image.Image) -> Dict[str, Any]:
        """Generate image caption using BLIP"""
        try:
            caption_result = self.models['image_captioning'](image)
            caption = caption_result[0]['generated_text'] if caption_result else "No caption generated"
            
            return {
                "caption": caption,
                "description": f"This image shows: {caption}",
                "confidence": caption_result[0].get('score', 0.0) if caption_result else 0.0
            }
        except Exception as e:
            logger.error(f"Error generating caption: {str(e)}")
            return {"caption": "Caption generation failed", "description": "Unable to generate description"}
    
    async def _detect_objects(self, image: Image.Image) -> Dict[str, Any]:
        """Detect objects in image using DETR"""
        try:
            detection_results = self.models['object_detection'](image)
            
            objects = []
            for detection in detection_results:
                objects.append({
                    "label": detection['label'],
                    "confidence": detection['score'],
                    "bbox": detection['box']
                })
            
            return {"objects": objects}
        except Exception as e:
            logger.error(f"Error in object detection: {str(e)}")
            return {"objects": []}
    
    async def _understand_scene(self, image: Image.Image) -> Dict[str, Any]:
        """Understand scene context using CLIP"""
        try:
            # Define scene categories
            scene_categories = [
                "indoor scene", "outdoor scene", "urban environment", "natural landscape",
                "office space", "home interior", "street scene", "park or garden",
                "beach or water", "mountain or hill", "forest or woods", "building or architecture"
            ]
            
            # Process with CLIP
            inputs = self.processors['clip'](
                text=scene_categories, 
                images=image, 
                return_tensors="pt", 
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.models['clip'](**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)
            
            # Get top scene predictions
            top_scenes = []
            for i, (category, prob) in enumerate(zip(scene_categories, probs[0])):
                if prob > 0.1:  # Only include confident predictions
                    top_scenes.append({
                        "scene": category,
                        "confidence": float(prob)
                    })
            
            # Sort by confidence
            top_scenes.sort(key=lambda x: x['confidence'], reverse=True)
            
            return {
                "primary_scene": top_scenes[0]['scene'] if top_scenes else "unknown",
                "scene_predictions": top_scenes[:3],
                "scene_confidence": top_scenes[0]['confidence'] if top_scenes else 0.0
            }
        except Exception as e:
            logger.error(f"Error in scene understanding: {str(e)}")
            return {"primary_scene": "unknown", "scene_predictions": [], "scene_confidence": 0.0}
    
    async def _transcribe_with_whisper(self, audio_path: str) -> Dict[str, Any]:
        """Transcribe audio using Whisper"""
        try:
            result = self.models['whisper'].transcribe(audio_path)
            
            return {
                "text": result["text"],
                "language": result["language"],
                "segments": [
                    {
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": segment["text"]
                    }
                    for segment in result["segments"]
                ]
            }
        except Exception as e:
            logger.error(f"Error in Whisper transcription: {str(e)}")
            return {"text": "", "language": "unknown", "segments": []}
    
    async def _extract_audio_features(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Extract audio features using librosa"""
        try:
            # Extract various audio features
            features = {}
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate)[0]
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroids))
            features['spectral_centroid_std'] = float(np.std(spectral_centroids))
            
            # MFCC features
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=13)
            features['mfcc_mean'] = np.mean(mfccs, axis=1).tolist()
            features['mfcc_std'] = np.std(mfccs, axis=1).tolist()
            
            # Chroma features
            chroma = librosa.feature.chroma(y=audio_data, sr=sample_rate)
            features['chroma_mean'] = np.mean(chroma, axis=1).tolist()
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio_data)
            features['zero_crossing_rate'] = float(np.mean(zcr))
            
            # Tempo
            tempo, _ = librosa.beat.beat_track(y=audio_data, sr=sample_rate)
            features['tempo'] = float(tempo)
            
            return {
                "features": features,
                "properties": {
                    "has_speech": features['zero_crossing_rate'] > 0.1,
                    "estimated_tempo": features['tempo'],
                    "spectral_complexity": features['spectral_centroid_std']
                }
            }
        except Exception as e:
            logger.error(f"Error extracting audio features: {str(e)}")
            return {"features": {}, "properties": {}}
    
    async def _classify_audio(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Classify audio content"""
        try:
            # Simple audio classification based on features
            features = await self._extract_audio_features(audio_data, sample_rate)
            
            classification = {
                "type": "unknown",
                "confidence": 0.0,
                "properties": {}
            }
            
            # Basic classification logic
            if features["properties"].get("has_speech", False):
                classification["type"] = "speech"
                classification["confidence"] = 0.8
            elif features["features"].get("tempo", 0) > 60:
                classification["type"] = "music"
                classification["confidence"] = 0.7
            else:
                classification["type"] = "ambient"
                classification["confidence"] = 0.6
            
            classification["properties"] = features["properties"]
            
            return classification
        except Exception as e:
            logger.error(f"Error in audio classification: {str(e)}")
            return {"type": "unknown", "confidence": 0.0, "properties": {}}
    
    async def _generate_text_embeddings(self, text: str) -> List[float]:
        """Generate text embeddings using SentenceTransformer"""
        try:
            embeddings = self.models['sentence_transformer'].encode(text)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating text embeddings: {str(e)}")
            return []
    
    async def _analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze text content"""
        try:
            words = text.split()
            sentences = text.split('.')
            
            analysis = {
                "word_count": len(words),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "avg_word_length": np.mean([len(word) for word in words]) if words else 0,
                "avg_sentence_length": len(words) / len(sentences) if sentences else 0,
                "language_detected": "en",  # Simplified - could use language detection
                "readability_score": self._calculate_readability(text),
                "sentiment": "neutral"  # Simplified - could use sentiment analysis
            }
            
            return analysis
        except Exception as e:
            logger.error(f"Error analyzing text: {str(e)}")
            return {}
    
    async def _summarize_text(self, text: str) -> Dict[str, Any]:
        """Summarize text content"""
        try:
            # Simple extractive summarization
            sentences = text.split('.')
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if len(sentences) <= 3:
                return {
                    "summary": text,
                    "key_points": sentences
                }
            
            # Take first and last sentences as summary (simplified)
            summary = f"{sentences[0]}. {sentences[-1]}."
            key_points = sentences[:3]
            
            return {
                "summary": summary,
                "key_points": key_points
            }
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            return {"summary": text, "key_points": []}
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate simple readability score"""
        try:
            words = text.split()
            sentences = text.split('.')
            
            if not words or not sentences:
                return 0.0
            
            avg_sentence_length = len(words) / len(sentences)
            avg_word_length = np.mean([len(word) for word in words])
            
            # Simplified readability score
            score = 100 - (avg_sentence_length * 1.5) - (avg_word_length * 2)
            return max(0, min(100, score))
        except:
            return 50.0  # Default score
    
    # Video processing helper methods
    
    async def _extract_key_frames(self, video_path: str, num_frames: int = 10) -> List[np.ndarray]:
        """Extract key frames from video"""
        try:
            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Calculate frame indices to extract
            frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
            
            frames = []
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
            
            cap.release()
            return frames
        except Exception as e:
            logger.error(f"Error extracting key frames: {str(e)}")
            return []
    
    async def _process_video_frame(self, frame: np.ndarray, frame_idx: int) -> Dict[str, Any]:
        """Process individual video frame"""
        try:
            # Convert numpy array to PIL Image
            frame_image = Image.fromarray(frame)
            
            # Process frame with image processing pipeline
            frame_result = await self.process_image(None, task="comprehensive")
            
            # Override the image processing to use our frame
            clip_results = await self._process_with_clip(frame_image)
            
            return {
                "frame_index": frame_idx,
                "analysis": {
                    "objects": [],  # Would be populated by object detection
                    "scene": "video_frame",
                    "caption": f"Frame {frame_idx} from video"
                },
                "embeddings": clip_results["embeddings"]
            }
        except Exception as e:
            logger.error(f"Error processing video frame {frame_idx}: {str(e)}")
            return {"frame_index": frame_idx, "analysis": {}, "embeddings": []}
    
    def _aggregate_frame_analysis(self, frame_analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate analysis from multiple frames"""
        try:
            if not frame_analyses:
                return {}
            
            # Count objects across frames
            all_objects = []
            for frame in frame_analyses:
                if "objects" in frame.get("analysis", {}):
                    all_objects.extend(frame["analysis"]["objects"])
            
            # Count unique objects
            object_counts = {}
            for obj in all_objects:
                label = obj.get("label", "unknown")
                object_counts[label] = object_counts.get(label, 0) + 1
            
            return {
                "total_frames_analyzed": len(frame_analyses),
                "unique_objects": list(object_counts.keys()),
                "object_frequency": object_counts,
                "dominant_objects": sorted(object_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            }
        except Exception as e:
            logger.error(f"Error aggregating frame analysis: {str(e)}")
            return {}
    
    # Summary generation methods
    
    def _generate_image_summary(self, analysis: Dict[str, Any]) -> str:
        """Generate human-readable summary for image analysis"""
        try:
            summary_parts = []
            
            if "caption" in analysis:
                summary_parts.append(f"Image content: {analysis['caption']}")
            
            if "objects" in analysis and analysis["objects"]:
                object_names = [obj["label"] for obj in analysis["objects"][:3]]
                summary_parts.append(f"Detected objects: {', '.join(object_names)}")
            
            if "scene" in analysis:
                scene_info = analysis["scene"]
                if isinstance(scene_info, dict) and "primary_scene" in scene_info:
                    summary_parts.append(f"Scene type: {scene_info['primary_scene']}")
            
            return ". ".join(summary_parts) if summary_parts else "Image processed successfully"
        except:
            return "Image analysis completed"
    
    def _generate_video_summary(self, analysis: Dict[str, Any], metadata: Dict[str, Any]) -> str:
        """Generate human-readable summary for video analysis"""
        try:
            duration = metadata.get("duration_seconds", 0)
            frame_count = metadata.get("frame_count", 0)
            
            summary_parts = [
                f"Video duration: {duration:.1f} seconds",
                f"Total frames: {frame_count}"
            ]
            
            if "aggregated" in analysis:
                agg = analysis["aggregated"]
                if "unique_objects" in agg and agg["unique_objects"]:
                    summary_parts.append(f"Objects detected: {', '.join(agg['unique_objects'][:3])}")
            
            return ". ".join(summary_parts)
        except:
            return "Video analysis completed"
    
    def _generate_audio_summary(self, analysis: Dict[str, Any], metadata: Dict[str, Any]) -> str:
        """Generate human-readable summary for audio analysis"""
        try:
            duration = metadata.get("duration_seconds", 0)
            summary_parts = [f"Audio duration: {duration:.1f} seconds"]
            
            if "transcription" in analysis and analysis["transcription"]:
                text = analysis["transcription"]
                word_count = len(text.split())
                summary_parts.append(f"Transcribed {word_count} words")
                
                if "language" in analysis:
                    summary_parts.append(f"Language: {analysis['language']}")
            
            if "classification" in analysis:
                class_info = analysis["classification"]
                if isinstance(class_info, dict) and "type" in class_info:
                    summary_parts.append(f"Audio type: {class_info['type']}")
            
            return ". ".join(summary_parts)
        except:
            return "Audio analysis completed"
    
    def _generate_text_summary(self, analysis: Dict[str, Any], text: str) -> str:
        """Generate human-readable summary for text analysis"""
        try:
            word_count = analysis.get("word_count", len(text.split()))
            sentence_count = analysis.get("sentence_count", len(text.split('.')))
            
            summary_parts = [
                f"Text length: {word_count} words, {sentence_count} sentences"
            ]
            
            if "readability_score" in analysis:
                score = analysis["readability_score"]
                summary_parts.append(f"Readability score: {score:.1f}/100")
            
            if "summary" in analysis and analysis["summary"] != text:
                summary_parts.append(f"Summary available")
            
            return ". ".join(summary_parts)
        except:
            return "Text analysis completed"
    
    # Concept extraction methods
    
    def _extract_image_concepts(self, analysis: Dict[str, Any]) -> List[str]:
        """Extract key concepts from image analysis"""
        concepts = []
        
        try:
            # Extract from objects
            if "objects" in analysis:
                for obj in analysis["objects"]:
                    if obj.get("confidence", 0) > 0.5:
                        concepts.append(obj["label"])
            
            # Extract from scene
            if "scene" in analysis:
                scene_info = analysis["scene"]
                if isinstance(scene_info, dict):
                    if "primary_scene" in scene_info:
                        concepts.append(scene_info["primary_scene"])
                    if "scene_predictions" in scene_info:
                        for pred in scene_info["scene_predictions"][:2]:
                            if pred.get("confidence", 0) > 0.3:
                                concepts.append(pred["scene"])
            
            # Extract from caption
            if "caption" in analysis:
                # Simple keyword extraction from caption
                caption_words = analysis["caption"].lower().split()
                important_words = [word for word in caption_words 
                                 if len(word) > 3 and word not in ['this', 'that', 'with', 'from']]
                concepts.extend(important_words[:3])
            
            return list(set(concepts))  # Remove duplicates
        except:
            return []
    
    def _extract_video_concepts(self, analysis: Dict[str, Any]) -> List[str]:
        """Extract key concepts from video analysis"""
        concepts = ["video"]
        
        try:
            if "aggregated" in analysis:
                agg = analysis["aggregated"]
                if "unique_objects" in agg:
                    concepts.extend(agg["unique_objects"][:5])
                if "dominant_objects" in agg:
                    for obj, count in agg["dominant_objects"][:3]:
                        concepts.append(f"{obj}_frequent")
            
            return list(set(concepts))
        except:
            return ["video"]
    
    def _extract_audio_concepts(self, analysis: Dict[str, Any]) -> List[str]:
        """Extract key concepts from audio analysis"""
        concepts = ["audio"]
        
        try:
            if "classification" in analysis:
                class_type = analysis["classification"].get("type", "unknown")
                concepts.append(class_type)
            
            if "language" in analysis:
                concepts.append(f"language_{analysis['language']}")
            
            if "transcription" in analysis and analysis["transcription"]:
                # Extract keywords from transcription
                text = analysis["transcription"].lower()
                words = text.split()
                # Simple keyword extraction
                important_words = [word for word in words 
                                 if len(word) > 4 and word.isalpha()]
                concepts.extend(important_words[:5])
            
            return list(set(concepts))
        except:
            return ["audio"]
    
    def _extract_text_concepts(self, text: str, analysis: Dict[str, Any]) -> List[str]:
        """Extract key concepts from text"""
        concepts = ["text"]
        
        try:
            # Simple keyword extraction
            words = text.lower().split()
            # Filter for meaningful words
            meaningful_words = [word for word in words 
                              if len(word) > 4 and word.isalpha() 
                              and word not in ['this', 'that', 'with', 'from', 'they', 'have', 'been']]
            
            # Get word frequency
            word_freq = {}
            for word in meaningful_words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # Get top words
            top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
            concepts.extend([word for word, freq in top_words if freq > 1])
            
            return list(set(concepts))
        except:
            return ["text"]
    
    # Utility methods
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        return {
            "models_loaded": list(self.models.keys()),
            "device": self.device,
            "capabilities": {
                "image_processing": ["clip", "vit", "object_detection", "image_captioning"],
                "video_processing": ["frame_extraction", "clip_analysis"],
                "audio_processing": ["whisper_transcription", "feature_extraction"],
                "text_processing": ["sentence_transformer", "analysis", "summarization"]
            }
        }
    
    def get_supported_formats(self) -> Dict[str, List[str]]:
        """Get supported file formats for each content type"""
        return {
            "image": ["jpg", "jpeg", "png", "gif", "bmp", "webp"],
            "video": ["mp4", "avi", "mov", "mkv", "webm", "flv"],
            "audio": ["mp3", "wav", "flac", "m4a", "ogg", "aac"],
            "text": ["txt", "md", "json", "csv"]
        }