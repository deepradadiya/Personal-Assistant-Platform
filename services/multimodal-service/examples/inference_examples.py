"""
Example inference functions for the Multimodal AI Engine
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.multimodal_engine import MultimodalAIEngine
from pipelines.preprocessing import ImagePreprocessor, AudioPreprocessor, VideoPreprocessor, TextPreprocessor
import json
from typing import Dict, Any
import tempfile
from PIL import Image
import numpy as np

async def example_image_processing():
    """Example of comprehensive image processing"""
    print("🖼️ Image Processing Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")  # Use CPU for example
    
    # Create a sample image for demonstration
    sample_image = Image.new('RGB', (224, 224), color=(100, 150, 200))
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
        sample_image.save(temp_file.name)
        image_path = temp_file.name
    
    try:
        # Process image with comprehensive analysis
        result = await engine.process_image(image_path, task="comprehensive")
        
        print(f"📊 Analysis Results:")
        print(f"   Summary: {result['summary']}")
        print(f"   Detected Concepts: {', '.join(result['detected_concepts'])}")
        
        if 'analysis' in result:
            analysis = result['analysis']
            if 'caption' in analysis:
                print(f"   Caption: {analysis['caption']}")
            if 'objects' in analysis:
                print(f"   Objects: {len(analysis['objects'])} detected")
            if 'scene' in analysis:
                scene = analysis['scene']
                if isinstance(scene, dict) and 'primary_scene' in scene:
                    print(f"   Scene: {scene['primary_scene']}")
        
        if 'embeddings' in result:
            embeddings = result['embeddings']
            if 'clip' in embeddings:
                print(f"   CLIP Embedding: {len(embeddings['clip'])} dimensions")
            if 'vit' in embeddings:
                print(f"   ViT Embedding: {len(embeddings['vit'])} dimensions")
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None
    finally:
        # Clean up
        if os.path.exists(image_path):
            os.unlink(image_path)

async def example_audio_processing():
    """Example of comprehensive audio processing"""
    print("\n🎵 Audio Processing Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")
    
    # Create a sample audio file for demonstration
    # Note: In a real scenario, you would use an actual audio file
    print("📝 Note: This example would process an actual audio file")
    print("   For demonstration, showing the expected structure:")
    
    # Simulate expected result structure
    simulated_result = {
        "content_type": "audio",
        "task": "comprehensive",
        "summary": "Audio duration: 10.5 seconds. Transcribed 25 words. Language: en. Audio type: speech",
        "detected_concepts": ["audio", "speech", "language_en", "conversation", "human"],
        "analysis": {
            "transcription": "This is a sample transcription of the audio content.",
            "language": "en",
            "classification": {"type": "speech", "confidence": 0.85},
            "audio_properties": {
                "has_speech": True,
                "estimated_tempo": 120.0,
                "spectral_complexity": 0.3
            }
        },
        "metadata": {
            "duration_seconds": 10.5,
            "sample_rate": 16000,
            "channels": 1
        }
    }
    
    print(f"📊 Expected Analysis Results:")
    print(f"   Summary: {simulated_result['summary']}")
    print(f"   Detected Concepts: {', '.join(simulated_result['detected_concepts'])}")
    print(f"   Transcription: {simulated_result['analysis']['transcription']}")
    print(f"   Language: {simulated_result['analysis']['language']}")
    print(f"   Audio Type: {simulated_result['analysis']['classification']['type']}")
    print(f"   Duration: {simulated_result['metadata']['duration_seconds']} seconds")
    
    return simulated_result

async def example_video_processing():
    """Example of comprehensive video processing"""
    print("\n🎬 Video Processing Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")
    
    print("📝 Note: This example would process an actual video file")
    print("   For demonstration, showing the expected structure:")
    
    # Simulate expected result structure
    simulated_result = {
        "content_type": "video",
        "task": "comprehensive",
        "summary": "Video duration: 30.0 seconds. Total frames: 750. Objects detected: person, car, building",
        "detected_concepts": ["video", "person", "car", "building", "urban_scene"],
        "analysis": {
            "key_frames": 10,
            "aggregated": {
                "unique_objects": ["person", "car", "building", "tree", "road"],
                "object_frequency": {"person": 8, "car": 6, "building": 4},
                "dominant_objects": [("person", 8), ("car", 6), ("building", 4)]
            }
        },
        "metadata": {
            "duration_seconds": 30.0,
            "frame_count": 750,
            "fps": 25.0,
            "width": 1920,
            "height": 1080
        }
    }
    
    print(f"📊 Expected Analysis Results:")
    print(f"   Summary: {simulated_result['summary']}")
    print(f"   Detected Concepts: {', '.join(simulated_result['detected_concepts'])}")
    print(f"   Duration: {simulated_result['metadata']['duration_seconds']} seconds")
    print(f"   Frame Count: {simulated_result['metadata']['frame_count']}")
    print(f"   Resolution: {simulated_result['metadata']['width']}x{simulated_result['metadata']['height']}")
    print(f"   Key Frames Extracted: {simulated_result['analysis']['key_frames']}")
    print(f"   Unique Objects: {', '.join(simulated_result['analysis']['aggregated']['unique_objects'][:5])}")
    
    return simulated_result

async def example_text_processing():
    """Example of comprehensive text processing"""
    print("\n📝 Text Processing Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")
    
    # Example text
    sample_text = """
    Artificial Intelligence (AI) is a rapidly evolving field that encompasses machine learning, 
    deep learning, natural language processing, and computer vision. Modern AI systems can 
    process multimodal data including images, text, audio, and video to provide comprehensive 
    understanding and analysis. The integration of different AI models like CLIP, Whisper, 
    and Vision Transformers enables powerful multimodal applications that can understand 
    and generate content across different modalities.
    """
    
    try:
        # Process text with comprehensive analysis
        result = await engine.process_text(sample_text, task="comprehensive")
        
        print(f"📊 Analysis Results:")
        print(f"   Summary: {result['summary']}")
        print(f"   Detected Concepts: {', '.join(result['detected_concepts'][:10])}")
        
        if 'analysis' in result:
            analysis = result['analysis']
            print(f"   Word Count: {analysis.get('word_count', 0)}")
            print(f"   Sentence Count: {analysis.get('sentence_count', 0)}")
            print(f"   Readability Score: {analysis.get('readability_score', 0):.1f}/100")
            
            if 'summary' in analysis:
                print(f"   Generated Summary: {analysis['summary']}")
        
        if 'embeddings' in result:
            embeddings = result['embeddings']
            if 'sentence_transformer' in embeddings:
                print(f"   Text Embedding: {len(embeddings['sentence_transformer'])} dimensions")
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None

async def example_batch_processing():
    """Example of batch processing multiple content types"""
    print("\n🔄 Batch Processing Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")
    
    # Sample texts for batch processing
    texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Computer vision enables machines to interpret visual information.",
        "Natural language processing helps computers understand human language.",
        "Deep learning uses neural networks with multiple layers."
    ]
    
    try:
        results = []
        for i, text in enumerate(texts):
            print(f"Processing text {i+1}/{len(texts)}...")
            result = await engine.process_text(text, task="embeddings")
            results.append({
                "text_id": i+1,
                "text": text[:50] + "..." if len(text) > 50 else text,
                "embedding_dim": len(result['embeddings']['sentence_transformer']),
                "concepts": result['detected_concepts'][:3]
            })
        
        print(f"\n📊 Batch Processing Results:")
        for result in results:
            print(f"   Text {result['text_id']}: {result['text']}")
            print(f"      Embedding: {result['embedding_dim']} dimensions")
            print(f"      Concepts: {', '.join(result['concepts'])}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None

async def example_model_comparison():
    """Example comparing different model outputs"""
    print("\n🔬 Model Comparison Example")
    print("=" * 50)
    
    # Initialize engine
    engine = MultimodalAIEngine(device="cpu")
    
    # Sample text
    text = "The future of artificial intelligence looks very promising with advances in deep learning."
    
    try:
        # Get comprehensive analysis
        result = await engine.process_text(text, task="comprehensive")
        
        print(f"📊 Model Comparison:")
        print(f"   Input Text: {text}")
        
        if 'embeddings' in result:
            embeddings = result['embeddings']
            if 'sentence_transformer' in embeddings:
                embedding = embeddings['sentence_transformer']
                print(f"   SentenceTransformer Embedding:")
                print(f"      Dimensions: {len(embedding)}")
                print(f"      Sample values: {embedding[:5]}")
        
        if 'analysis' in result:
            analysis = result['analysis']
            print(f"   Text Analysis:")
            print(f"      Word count: {analysis.get('word_count', 0)}")
            print(f"      Readability: {analysis.get('readability_score', 0):.1f}/100")
            print(f"      Language: {analysis.get('language_detected', 'unknown')}")
        
        print(f"   Detected Concepts: {', '.join(result['detected_concepts'])}")
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None

async def main():
    """Run all examples"""
    print("🚀 Multimodal AI Engine Examples")
    print("=" * 60)
    
    # Run examples
    await example_text_processing()
    await example_batch_processing()
    await example_model_comparison()
    await example_image_processing()
    await example_audio_processing()
    await example_video_processing()
    
    print("\n✨ All examples completed!")
    print("Note: Some examples use simulated data for demonstration purposes.")

if __name__ == "__main__":
    asyncio.run(main())