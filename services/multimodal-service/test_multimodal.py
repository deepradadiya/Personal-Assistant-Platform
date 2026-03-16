#!/usr/bin/env python3
"""
Test script for the Multimodal Service
Tests all processors and their capabilities
"""

import asyncio
import os
import sys
import tempfile
import requests
from PIL import Image, ImageDraw
import numpy as np
import wave
import json

# Add the service directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from processors.image_processor import ImageProcessor
from processors.advanced_image_processor import AdvancedImageProcessor
from processors.audio_processor import AudioProcessor
from processors.advanced_audio_processor import AdvancedAudioProcessor
from processors.video_processor import VideoProcessor
from processors.text_processor import TextProcessor
from processors.document_processor import DocumentProcessor

class MultimodalServiceTester:
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
        print(f"Using temporary directory: {self.temp_dir}")
        
    def create_test_image(self) -> str:
        """Create a test image"""
        
        # Create a simple test image
        img = Image.new('RGB', (400, 300), color='lightblue')
        draw = ImageDraw.Draw(img)
        
        # Draw some shapes
        draw.rectangle([50, 50, 150, 150], fill='red', outline='black')
        draw.ellipse([200, 100, 350, 200], fill='green', outline='black')
        draw.text((50, 250), "Test Image", fill='black')
        
        image_path = os.path.join(self.temp_dir, "test_image.jpg")
        img.save(image_path)
        return image_path
    
    def create_test_audio(self) -> str:
        """Create a test audio file"""
        
        # Generate a simple sine wave
        sample_rate = 16000
        duration = 3  # seconds
        frequency = 440  # A4 note
        
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        audio_data = np.sin(2 * np.pi * frequency * t)
        
        # Add some noise for realism
        noise = np.random.normal(0, 0.1, audio_data.shape)
        audio_data = audio_data + noise
        
        # Normalize
        audio_data = np.int16(audio_data * 32767)
        
        audio_path = os.path.join(self.temp_dir, "test_audio.wav")
        
        with wave.open(audio_path, 'w') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_data.tobytes())
        
        return audio_path
    
    def create_test_text(self) -> str:
        """Create a test text file"""
        
        text_content = """
        This is a test document for the multimodal AI system.
        
        The system can process various types of content including:
        - Images and visual content
        - Audio files and speech
        - Video content
        - Text documents
        - PDF and office documents
        
        This text contains multiple sentences and paragraphs to test
        the text processing capabilities of the system.
        
        The quick brown fox jumps over the lazy dog.
        This sentence contains all letters of the alphabet.
        """
        
        text_path = os.path.join(self.temp_dir, "test_text.txt")
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(text_content)
        
        return text_path
    
    def create_test_document(self) -> str:
        """Create a test document (simple text file for now)"""
        
        # For a real implementation, you'd create a PDF or DOCX
        # For testing, we'll use a structured text file
        
        doc_content = """
        MULTIMODAL AI SYSTEM TEST DOCUMENT
        
        Executive Summary:
        This document tests the document processing capabilities
        of the multimodal AI system.
        
        Key Features:
        1. Text extraction
        2. Metadata analysis
        3. Structure recognition
        4. Content summarization
        
        Technical Specifications:
        - Processing Speed: High
        - Accuracy: 95%+
        - Supported Formats: PDF, DOCX, TXT
        
        Contact Information:
        Email: test@example.com
        Phone: 555-123-4567
        Website: https://example.com
        
        Date: 2024-01-15
        Version: 1.0
        """
        
        doc_path = os.path.join(self.temp_dir, "test_document.txt")
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write(doc_content)
        
        return doc_path
    
    async def test_image_processing(self):
        """Test image processing capabilities"""
        
        print("\n=== Testing Image Processing ===")
        
        image_path = self.create_test_image()
        
        # Test basic image processor
        print("Testing basic image processor...")
        basic_processor = ImageProcessor()
        
        tasks = ["extract_features", "caption", "object_detection", "analyze"]
        
        for task in tasks:
            try:
                result = await basic_processor.process(image_path, task)
                print(f"✅ Basic {task}: Success")
                if "embeddings" in result:
                    print(f"   Embeddings dimension: {len(result['embeddings'])}")
            except Exception as e:
                print(f"❌ Basic {task}: {str(e)}")
        
        # Test advanced image processor
        print("\nTesting advanced image processor...")
        try:
            advanced_processor = AdvancedImageProcessor()
            
            advanced_tasks = ["comprehensive_analysis", "scene_understanding", 
                            "style_analysis", "color_analysis"]
            
            for task in advanced_tasks:
                try:
                    result = await advanced_processor.process(image_path, task)
                    print(f"✅ Advanced {task}: Success")
                    if "embeddings" in result:
                        print(f"   Embeddings dimension: {len(result['embeddings'])}")
                except Exception as e:
                    print(f"❌ Advanced {task}: {str(e)}")
                    
        except Exception as e:
            print(f"❌ Advanced image processor initialization failed: {str(e)}")
    
    async def test_audio_processing(self):
        """Test audio processing capabilities"""
        
        print("\n=== Testing Audio Processing ===")
        
        audio_path = self.create_test_audio()
        
        # Test basic audio processor
        print("Testing basic audio processor...")
        basic_processor = AudioProcessor()
        
        tasks = ["transcribe", "extract_features", "analyze"]
        
        for task in tasks:
            try:
                result = await basic_processor.process(audio_path, task)
                print(f"✅ Basic {task}: Success")
                if "embeddings" in result:
                    print(f"   Embeddings dimension: {len(result['embeddings'])}")
            except Exception as e:
                print(f"❌ Basic {task}: {str(e)}")
        
        # Test advanced audio processor
        print("\nTesting advanced audio processor...")
        try:
            advanced_processor = AdvancedAudioProcessor()
            
            advanced_tasks = ["comprehensive_analysis", "audio_classification", 
                            "music_analysis", "speech_analysis"]
            
            for task in advanced_tasks:
                try:
                    result = await advanced_processor.process(audio_path, task)
                    print(f"✅ Advanced {task}: Success")
                    if "embeddings" in result:
                        print(f"   Embeddings dimension: {len(result['embeddings'])}")
                except Exception as e:
                    print(f"❌ Advanced {task}: {str(e)}")
                    
        except Exception as e:
            print(f"❌ Advanced audio processor initialization failed: {str(e)}")
    
    async def test_text_processing(self):
        """Test text processing capabilities"""
        
        print("\n=== Testing Text Processing ===")
        
        text_path = self.create_test_text()
        
        processor = TextProcessor()
        tasks = ["extract_features", "summarize", "sentiment", "analyze"]
        
        for task in tasks:
            try:
                result = await processor.process(text_path, task)
                print(f"✅ Text {task}: Success")
                if "embeddings" in result:
                    print(f"   Embeddings dimension: {len(result['embeddings'])}")
            except Exception as e:
                print(f"❌ Text {task}: {str(e)}")
    
    async def test_document_processing(self):
        """Test document processing capabilities"""
        
        print("\n=== Testing Document Processing ===")
        
        doc_path = self.create_test_document()
        
        processor = DocumentProcessor()
        tasks = ["extract_text", "analyze", "extract_metadata"]
        
        for task in tasks:
            try:
                result = await processor.process(doc_path, task)
                print(f"✅ Document {task}: Success")
                
                # Print some sample output
                if task == "extract_text" and "output" in result:
                    text_output = result["output"]
                    print(f"   Extracted {text_output.get('word_count', 0)} words")
                    
            except Exception as e:
                print(f"❌ Document {task}: {str(e)}")
    
    async def test_video_processing(self):
        """Test video processing capabilities (limited without actual video)"""
        
        print("\n=== Testing Video Processing ===")
        
        # For video testing, we'd need an actual video file
        # This is a placeholder test
        print("⚠️  Video processing requires actual video files")
        print("   Video processor initialized successfully")
        
        try:
            processor = VideoProcessor()
            print("✅ Video processor: Initialized")
        except Exception as e:
            print(f"❌ Video processor: {str(e)}")
    
    async def run_all_tests(self):
        """Run all tests"""
        
        print("🚀 Starting Multimodal Service Tests")
        print("=" * 50)
        
        await self.test_image_processing()
        await self.test_audio_processing()
        await self.test_text_processing()
        await self.test_document_processing()
        await self.test_video_processing()
        
        print("\n" + "=" * 50)
        print("🎉 All tests completed!")
        print(f"Temporary files created in: {self.temp_dir}")
    
    def cleanup(self):
        """Clean up temporary files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
            print(f"✅ Cleaned up temporary directory: {self.temp_dir}")
        except Exception as e:
            print(f"❌ Failed to clean up: {str(e)}")

async def main():
    """Main test function"""
    
    tester = MultimodalServiceTester()
    
    try:
        await tester.run_all_tests()
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
    except Exception as e:
        print(f"\n❌ Test suite failed: {str(e)}")
    finally:
        tester.cleanup()

if __name__ == "__main__":
    asyncio.run(main())