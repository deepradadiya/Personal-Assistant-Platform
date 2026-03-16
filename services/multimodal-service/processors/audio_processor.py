import whisper
import librosa
import numpy as np
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import os

class AudioProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load Whisper for transcription
        self.whisper_model = whisper.load_model("base")
        
        # Load Wav2Vec2 for embeddings
        self.wav2vec_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
        self.wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        
    async def process(self, file_path: str, task: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if task == "transcribe":
            return await self._transcribe_audio(file_path)
        elif task == "extract_features" or task == "embeddings":
            return await self._extract_embeddings(file_path)
        elif task == "analyze":
            return await self._analyze_audio(file_path)
        elif task == "speech_to_text":
            return await self._transcribe_audio(file_path)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _transcribe_audio(self, file_path: str):
        # Use Whisper for transcription
        result = self.whisper_model.transcribe(file_path)
        
        return {
            "output": {
                "transcription": result["text"],
                "language": result.get("language", "unknown"),
                "segments": result.get("segments", []),
                "model": "Whisper Base"
            }
        }
    
    async def _extract_embeddings(self, file_path: str):
        # Load audio file
        audio, sample_rate = librosa.load(file_path, sr=16000)
        
        # Process with Wav2Vec2
        inputs = self.wav2vec_processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.wav2vec_model(**inputs)
            # Use mean pooling over time dimension
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy().tolist()
        
        return {
            "output": {
                "embeddings_shape": len(embeddings),
                "duration": len(audio) / sample_rate,
                "sample_rate": sample_rate,
                "model": "Wav2Vec2 Base"
            },
            "embeddings": embeddings
        }
    
    async def _analyze_audio(self, file_path: str):
        # Load audio for analysis
        audio, sample_rate = librosa.load(file_path, sr=16000)
        
        # Basic audio features
        duration = len(audio) / sample_rate
        rms_energy = np.sqrt(np.mean(audio**2))
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio))
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)[0]
        
        # Get transcription
        transcription_result = await self._transcribe_audio(file_path)
        
        # Get embeddings
        embeddings_result = await self._extract_embeddings(file_path)
        
        return {
            "output": {
                "duration": duration,
                "sample_rate": sample_rate,
                "rms_energy": float(rms_energy),
                "zero_crossing_rate": float(zero_crossing_rate),
                "spectral_centroid_mean": float(np.mean(spectral_centroids)),
                "spectral_rolloff_mean": float(np.mean(spectral_rolloff)),
                "transcription": transcription_result["output"]["transcription"],
                "language": transcription_result["output"]["language"],
                "has_embeddings": True
            },
            "embeddings": embeddings_result["embeddings"]
        }