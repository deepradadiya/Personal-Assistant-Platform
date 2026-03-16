import librosa
import numpy as np
import torch
import whisper
from transformers import Wav2Vec2Processor, Wav2Vec2Model, pipeline
import scipy.signal
from scipy.fft import fft
import os
from typing import Dict, Any, List, Tuple
import json

class AdvancedAudioProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load models
        self._load_models()
        
        # Audio processing parameters
        self.sample_rate = 16000
        self.hop_length = 512
        self.n_fft = 2048
        
    def _load_models(self):
        """Load all required models"""
        
        # Whisper for transcription
        self.whisper_model = whisper.load_model("base")
        
        # Wav2Vec2 for embeddings
        self.wav2vec_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
        self.wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        
        # Audio classification pipeline
        self.audio_classifier = pipeline(
            "audio-classification",
            model="MIT/ast-finetuned-audioset-10-10-0.4593",
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Emotion recognition (if available)
        try:
            self.emotion_classifier = pipeline(
                "audio-classification",
                model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
                device=0 if torch.cuda.is_available() else -1
            )
        except:
            self.emotion_classifier = None
            print("Emotion recognition model not available")
        
        print("Audio models loaded successfully")
    
    async def process(self, file_path: str, task: str) -> Dict[str, Any]:
        """Main processing function"""
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if task == "comprehensive_analysis":
            return await self._comprehensive_analysis(file_path)
        elif task == "transcribe_detailed":
            return await self._detailed_transcription(file_path)
        elif task == "audio_classification":
            return await self._classify_audio(file_path)
        elif task == "emotion_recognition":
            return await self._recognize_emotion(file_path)
        elif task == "music_analysis":
            return await self._analyze_music(file_path)
        elif task == "speech_analysis":
            return await self._analyze_speech(file_path)
        elif task == "audio_fingerprint":
            return await self._generate_audio_fingerprint(file_path)
        elif task == "noise_analysis":
            return await self._analyze_noise(file_path)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _comprehensive_analysis(self, file_path: str) -> Dict[str, Any]:
        """Comprehensive audio analysis"""
        
        # Load audio
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        
        results = {}
        
        # Basic audio properties
        results["audio_properties"] = await self._extract_basic_properties(audio, sr)
        
        # Transcription
        transcription = await self._detailed_transcription(file_path)
        results["transcription"] = transcription["output"]
        
        # Audio classification
        classification = await self._classify_audio(file_path)
        results["classification"] = classification["output"]
        
        # Spectral analysis
        results["spectral_analysis"] = await self._analyze_spectrum(audio, sr)
        
        # Rhythm analysis
        results["rhythm_analysis"] = await self._analyze_rhythm(audio, sr)
        
        # Harmonic analysis
        results["harmonic_analysis"] = await self._analyze_harmony(audio, sr)
        
        # Audio quality metrics
        results["quality_metrics"] = await self._assess_audio_quality(audio, sr)
        
        # Extract embeddings
        embeddings_result = await self._extract_embeddings(file_path)
        
        return {
            "output": results,
            "embeddings": embeddings_result["embeddings"]
        }
    
    async def _extract_basic_properties(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Extract basic audio properties"""
        
        duration = len(audio) / sr
        
        # RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        
        # MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        
        return {
            "duration_seconds": float(duration),
            "sample_rate": sr,
            "total_samples": len(audio),
            "rms_energy": {
                "mean": float(np.mean(rms)),
                "std": float(np.std(rms)),
                "max": float(np.max(rms))
            },
            "zero_crossing_rate": {
                "mean": float(np.mean(zcr)),
                "std": float(np.std(zcr))
            },
            "spectral_centroid": {
                "mean": float(np.mean(spectral_centroids)),
                "std": float(np.std(spectral_centroids))
            },
            "spectral_rolloff": {
                "mean": float(np.mean(spectral_rolloff)),
                "std": float(np.std(spectral_rolloff))
            },
            "mfcc_features": {
                "shape": mfccs.shape,
                "mean_per_coefficient": np.mean(mfccs, axis=1).tolist()
            }
        }
    
    async def _detailed_transcription(self, file_path: str) -> Dict[str, Any]:
        """Detailed transcription with timestamps and confidence"""
        
        result = self.whisper_model.transcribe(
            file_path,
            word_timestamps=True,
            verbose=False
        )
        
        # Process segments for detailed analysis
        detailed_segments = []
        for segment in result.get("segments", []):
            segment_info = {
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
                "confidence": segment.get("avg_logprob", 0.0),
                "word_count": len(segment["text"].split()),
                "speaking_rate": len(segment["text"].split()) / max(segment["end"] - segment["start"], 0.1)
            }
            
            # Add word-level timestamps if available
            if "words" in segment:
                segment_info["words"] = [
                    {
                        "word": word["word"],
                        "start": word["start"],
                        "end": word["end"],
                        "confidence": word.get("probability", 0.0)
                    }
                    for word in segment["words"]
                ]
            
            detailed_segments.append(segment_info)
        
        # Overall statistics
        full_text = result["text"]
        total_words = len(full_text.split())
        total_duration = detailed_segments[-1]["end"] if detailed_segments else 0
        
        return {
            "output": {
                "full_transcription": full_text,
                "language": result.get("language", "unknown"),
                "segments": detailed_segments,
                "statistics": {
                    "total_words": total_words,
                    "total_duration": total_duration,
                    "average_speaking_rate": total_words / max(total_duration, 0.1),
                    "segment_count": len(detailed_segments),
                    "average_confidence": np.mean([s["confidence"] for s in detailed_segments]) if detailed_segments else 0.0
                },
                "model": "Whisper Base"
            }
        }
    
    async def _classify_audio(self, file_path: str) -> Dict[str, Any]:
        """Classify audio content"""
        
        try:
            # Load and resample audio for the classifier
            audio, sr = librosa.load(file_path, sr=16000)
            
            # Use the audio classification pipeline
            results = self.audio_classifier(audio)
            
            # Process results
            classifications = []
            for result in results[:10]:  # Top 10 predictions
                classifications.append({
                    "label": result["label"],
                    "confidence": float(result["score"])
                })
            
            # Categorize results
            categories = self._categorize_audio_labels(classifications)
            
            return {
                "output": {
                    "primary_classification": classifications[0]["label"] if classifications else "unknown",
                    "all_classifications": classifications,
                    "categories": categories,
                    "model": "AST AudioSet"
                }
            }
            
        except Exception as e:
            return {
                "output": {
                    "error": f"Classification failed: {str(e)}",
                    "primary_classification": "unknown",
                    "all_classifications": [],
                    "categories": {}
                }
            }
    
    def _categorize_audio_labels(self, classifications: List[Dict]) -> Dict[str, List[Dict]]:
        """Categorize audio classification results"""
        
        categories = {
            "music": [],
            "speech": [],
            "nature": [],
            "mechanical": [],
            "human": [],
            "other": []
        }
        
        music_keywords = ["music", "song", "instrument", "melody", "rhythm", "beat"]
        speech_keywords = ["speech", "voice", "talk", "conversation", "narration"]
        nature_keywords = ["bird", "water", "wind", "rain", "animal", "nature"]
        mechanical_keywords = ["engine", "machine", "motor", "mechanical", "electronic"]
        human_keywords = ["laugh", "cry", "cough", "sneeze", "applause", "footsteps"]
        
        for classification in classifications:
            label = classification["label"].lower()
            categorized = False
            
            for keyword in music_keywords:
                if keyword in label:
                    categories["music"].append(classification)
                    categorized = True
                    break
            
            if not categorized:
                for keyword in speech_keywords:
                    if keyword in label:
                        categories["speech"].append(classification)
                        categorized = True
                        break
            
            if not categorized:
                for keyword in nature_keywords:
                    if keyword in label:
                        categories["nature"].append(classification)
                        categorized = True
                        break
            
            if not categorized:
                for keyword in mechanical_keywords:
                    if keyword in label:
                        categories["mechanical"].append(classification)
                        categorized = True
                        break
            
            if not categorized:
                for keyword in human_keywords:
                    if keyword in label:
                        categories["human"].append(classification)
                        categorized = True
                        break
            
            if not categorized:
                categories["other"].append(classification)
        
        # Remove empty categories
        categories = {k: v for k, v in categories.items() if v}
        
        return categories
    
    async def _recognize_emotion(self, file_path: str) -> Dict[str, Any]:
        """Recognize emotion in speech"""
        
        if not self.emotion_classifier:
            return {
                "output": {
                    "error": "Emotion recognition model not available",
                    "emotions": []
                }
            }
        
        try:
            audio, sr = librosa.load(file_path, sr=16000)
            results = self.emotion_classifier(audio)
            
            emotions = []
            for result in results:
                emotions.append({
                    "emotion": result["label"],
                    "confidence": float(result["score"])
                })
            
            return {
                "output": {
                    "primary_emotion": emotions[0]["emotion"] if emotions else "neutral",
                    "all_emotions": emotions,
                    "model": "Wav2Vec2 Emotion Recognition"
                }
            }
            
        except Exception as e:
            return {
                "output": {
                    "error": f"Emotion recognition failed: {str(e)}",
                    "emotions": []
                }
            }
    
    async def _analyze_spectrum(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Analyze frequency spectrum"""
        
        # Compute FFT
        fft_result = fft(audio)
        magnitude = np.abs(fft_result)
        frequencies = np.fft.fftfreq(len(audio), 1/sr)
        
        # Only take positive frequencies
        positive_freq_idx = frequencies > 0
        frequencies = frequencies[positive_freq_idx]
        magnitude = magnitude[positive_freq_idx]
        
        # Find dominant frequencies
        peak_indices = scipy.signal.find_peaks(magnitude, height=np.max(magnitude) * 0.1)[0]
        dominant_frequencies = frequencies[peak_indices]
        dominant_magnitudes = magnitude[peak_indices]
        
        # Sort by magnitude
        sorted_indices = np.argsort(dominant_magnitudes)[::-1]
        top_frequencies = dominant_frequencies[sorted_indices[:10]]
        
        # Frequency band analysis
        frequency_bands = {
            "sub_bass": (20, 60),
            "bass": (60, 250),
            "low_midrange": (250, 500),
            "midrange": (500, 2000),
            "upper_midrange": (2000, 4000),
            "presence": (4000, 6000),
            "brilliance": (6000, 20000)
        }
        
        band_energies = {}
        for band_name, (low_freq, high_freq) in frequency_bands.items():
            band_mask = (frequencies >= low_freq) & (frequencies <= high_freq)
            band_energy = np.sum(magnitude[band_mask])
            band_energies[band_name] = float(band_energy)
        
        return {
            "dominant_frequencies_hz": top_frequencies.tolist(),
            "frequency_range": {
                "min_hz": float(np.min(frequencies)),
                "max_hz": float(np.max(frequencies))
            },
            "frequency_band_energies": band_energies,
            "spectral_peak_count": len(peak_indices),
            "spectral_centroid_hz": float(np.sum(frequencies * magnitude) / np.sum(magnitude))
        }
    
    async def _analyze_rhythm(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Analyze rhythm and tempo"""
        
        # Tempo estimation
        tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)
        
        # Onset detection
        onset_frames = librosa.onset.onset_detect(y=audio, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        
        # Rhythm regularity (coefficient of variation of inter-onset intervals)
        if len(onset_times) > 1:
            inter_onset_intervals = np.diff(onset_times)
            rhythm_regularity = 1 - (np.std(inter_onset_intervals) / np.mean(inter_onset_intervals))
        else:
            rhythm_regularity = 0.0
        
        # Beat strength
        beat_times = librosa.frames_to_time(beats, sr=sr)
        
        return {
            "estimated_tempo_bpm": float(tempo),
            "beat_count": len(beats),
            "onset_count": len(onset_frames),
            "rhythm_regularity": float(rhythm_regularity),
            "beat_times": beat_times.tolist()[:20],  # First 20 beats
            "onset_times": onset_times.tolist()[:20],  # First 20 onsets
            "rhythmic_complexity": float(len(onset_frames) / max(len(beats), 1))
        }
    
    async def _analyze_harmony(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Analyze harmonic content"""
        
        # Harmonic-percussive separation
        harmonic, percussive = librosa.effects.hpss(audio)
        
        # Chroma features (pitch class profiles)
        chroma = librosa.feature.chroma_stft(y=harmonic, sr=sr)
        
        # Tonnetz (tonal centroid features)
        tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
        
        # Key estimation (simplified)
        chroma_mean = np.mean(chroma, axis=1)
        key_index = np.argmax(chroma_mean)
        keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        estimated_key = keys[key_index]
        
        # Harmonic-to-percussive ratio
        harmonic_energy = np.sum(harmonic ** 2)
        percussive_energy = np.sum(percussive ** 2)
        hp_ratio = harmonic_energy / max(percussive_energy, 1e-10)
        
        return {
            "estimated_key": estimated_key,
            "key_confidence": float(chroma_mean[key_index]),
            "harmonic_percussive_ratio": float(hp_ratio),
            "chroma_vector": chroma_mean.tolist(),
            "tonal_complexity": float(np.std(tonnetz)),
            "harmonic_energy_ratio": float(harmonic_energy / (harmonic_energy + percussive_energy))
        }
    
    async def _assess_audio_quality(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Assess audio quality metrics"""
        
        # Signal-to-noise ratio estimation
        # Use spectral subtraction method for noise estimation
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        
        # Estimate noise floor (bottom 10th percentile)
        noise_floor = np.percentile(magnitude, 10)
        signal_power = np.mean(magnitude)
        snr_estimate = 20 * np.log10(signal_power / max(noise_floor, 1e-10))
        
        # Dynamic range
        dynamic_range = 20 * np.log10(np.max(np.abs(audio)) / max(np.mean(np.abs(audio)), 1e-10))
        
        # Clipping detection
        clipping_ratio = np.sum(np.abs(audio) > 0.99) / len(audio)
        
        # Silence detection
        silence_threshold = 0.01
        silence_ratio = np.sum(np.abs(audio) < silence_threshold) / len(audio)
        
        # Frequency response analysis
        freqs = np.fft.fftfreq(len(audio), 1/sr)
        fft_magnitude = np.abs(np.fft.fft(audio))
        
        # High frequency content (above 8kHz)
        high_freq_mask = np.abs(freqs) > 8000
        high_freq_energy = np.sum(fft_magnitude[high_freq_mask])
        total_energy = np.sum(fft_magnitude)
        high_freq_ratio = high_freq_energy / max(total_energy, 1e-10)
        
        return {
            "estimated_snr_db": float(snr_estimate),
            "dynamic_range_db": float(dynamic_range),
            "clipping_ratio": float(clipping_ratio),
            "silence_ratio": float(silence_ratio),
            "high_frequency_content": float(high_freq_ratio),
            "quality_score": float(min(100, max(0, (snr_estimate + 20) * 2)))  # Normalized quality score
        }
    
    async def _extract_embeddings(self, file_path: str) -> Dict[str, Any]:
        """Extract audio embeddings using Wav2Vec2"""
        
        # Load audio
        audio, sr = librosa.load(file_path, sr=16000)
        
        # Process with Wav2Vec2
        inputs = self.wav2vec_processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.wav2vec_model(**inputs)
            # Use mean pooling over time dimension
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy().tolist()
        
        return {
            "embeddings": embeddings,
            "embedding_model": "Wav2Vec2 Base",
            "embedding_dimension": len(embeddings)
        }
    
    async def _generate_audio_fingerprint(self, file_path: str) -> Dict[str, Any]:
        """Generate audio fingerprint for identification"""
        
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        
        # Extract multiple features for fingerprinting
        features = {}
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features["spectral_centroid"] = np.mean(spectral_centroids)
        
        # MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features["mfcc_mean"] = np.mean(mfccs, axis=1).tolist()
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        features["chroma_mean"] = np.mean(chroma, axis=1).tolist()
        
        # Tempo
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        features["tempo"] = float(tempo)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features["zcr_mean"] = float(np.mean(zcr))
        
        # Create a hash-like fingerprint
        fingerprint_vector = (
            [features["spectral_centroid"]] +
            features["mfcc_mean"] +
            features["chroma_mean"] +
            [features["tempo"], features["zcr_mean"]]
        )
        
        return {
            "output": {
                "fingerprint_features": features,
                "fingerprint_vector": fingerprint_vector,
                "fingerprint_dimension": len(fingerprint_vector)
            }
        }