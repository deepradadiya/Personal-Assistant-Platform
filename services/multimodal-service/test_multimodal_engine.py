"""
Comprehensive test suite for the Multimodal AI Engine
"""

import pytest
import asyncio
import numpy as np
from PIL import Image
import tempfile
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from engines.multimodal_engine import MultimodalAIEngine
from pipelines.preprocessing import ImagePreprocessor, AudioPreprocessor, VideoPreprocessor, TextPreprocessor

class TestMultimodalAIEngine:
    """Test suite for MultimodalAIEngine"""
    
    @pytest.fixture
    def engine(self):
        """Create engine instance for testing"""
        return MultimodalAIEngine(device="cpu")  # Use CPU for testing
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing"""
        # Create a simple test image
        image = Image.new('RGB', (224, 224), color='red')
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        image.save(temp_file.name)
        temp_file.close()
        
        yield temp_file.name
        
        # Cleanup
        os.unlink(temp_file.name)
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing"""
        return """
        This is a sample text for testing the multimodal AI engine. 
        It contains multiple sentences and various concepts like artificial intelligence, 
        machine learning, and natural language processing. The text is designed to test 
        the text processing capabilities of the engine including embedding generation, 
        analysis, and concept extraction.
        """
    
    def test_engine_initialization(self, engine):
        """Test engine initialization"""
        assert engine is not None
        assert engine.device in ["cpu", "cuda"]
        assert "clip" in engine.models
        assert "vit" in engine.models
        assert "whisper" in engine.models
        assert "sentence_transformer" in engine.models
    
    def test_get_model_info(self, engine):
        """Test model info retrieval"""
        info = engine.get_model_info()
        
        assert "models_loaded" in info
        assert "device" in info
        assert "capabilities" in info
        
        assert "clip" in info["models_loaded"]
        assert "vit" in info["models_loaded"]
        assert "whisper" in info["models_loaded"]
        assert "sentence_transformer" in info["models_loaded"]
    
    def test_get_supported_formats(self, engine):
        """Test supported formats retrieval"""
        formats = engine.get_supported_formats()
        
        assert "image" in formats
        assert "video" in formats
        assert "audio" in formats
        assert "text" in formats
        
        assert "jpg" in formats["image"]
        assert "mp4" in formats["video"]
        assert "wav" in formats["audio"]
        assert "txt" in formats["text"]
    
    @pytest.mark.asyncio
    async def test_text_processing(self, engine, sample_text):
        """Test text processing functionality"""
        result = await engine.process_text(sample_text, task="comprehensive")
        
        # Check basic structure
        assert "content_type" in result
        assert result["content_type"] == "text"
        assert "task" in result
        assert "analysis" in result
        assert "embeddings" in result
        assert "summary" in result
        assert "detected_concepts" in result
        
        # Check embeddings
        assert "sentence_transformer" in result["embeddings"]
        embeddings = result["embeddings"]["sentence_transformer"]
        assert isinstance(embeddings, list)
        assert len(embeddings) > 0
        
        # Check analysis
        analysis = result["analysis"]
        assert "word_count" in analysis
        assert "sentence_count" in analysis
        assert analysis["word_count"] > 0
        assert analysis["sentence_count"] > 0
        
        # Check concepts
        concepts = result["detected_concepts"]
        assert isinstance(concepts, list)
        assert len(concepts) > 0
        assert "text" in concepts  # Should always include content type
    
    @pytest.mark.asyncio
    async def test_text_processing_tasks(self, engine, sample_text):
        """Test different text processing tasks"""
        tasks = ["comprehensive", "embeddings", "analysis", "summarize"]
        
        for task in tasks:
            result = await engine.process_text(sample_text, task=task)
            assert result["task"] == task
            assert "summary" in result
    
    @pytest.mark.asyncio
    async def test_image_processing_mock(self, engine):
        """Test image processing with mock data (without actual file)"""
        # This test checks the structure without requiring actual image files
        # In a real test environment, you would use actual image files
        
        # Test that the engine has the required methods
        assert hasattr(engine, 'process_image')
        assert hasattr(engine, '_process_with_clip')
        assert hasattr(engine, '_process_with_vit')
        assert hasattr(engine, '_generate_image_caption')
        assert hasattr(engine, '_detect_objects')
        assert hasattr(engine, '_understand_scene')
    
    def test_concept_extraction_methods(self, engine):
        """Test concept extraction methods"""
        # Test image concept extraction
        image_analysis = {
            "objects": [
                {"label": "person", "confidence": 0.9},
                {"label": "car", "confidence": 0.8}
            ],
            "scene": {
                "primary_scene": "street scene",
                "scene_predictions": [
                    {"scene": "urban environment", "confidence": 0.7}
                ]
            },
            "caption": "A person walking near a car"
        }
        
        concepts = engine._extract_image_concepts(image_analysis)
        assert isinstance(concepts, list)
        assert "person" in concepts
        assert "car" in concepts
        assert "street scene" in concepts
        
        # Test text concept extraction
        text = "artificial intelligence machine learning deep learning"
        analysis = {"word_count": 6}
        
        concepts = engine._extract_text_concepts(text, analysis)
        assert isinstance(concepts, list)
        assert "text" in concepts
        assert any("artificial" in concept or "intelligence" in concept for concept in concepts)
    
    def test_summary_generation_methods(self, engine):
        """Test summary generation methods"""
        # Test image summary
        image_analysis = {
            "caption": "A beautiful sunset over mountains",
            "objects": [{"label": "mountain", "confidence": 0.9}],
            "scene": {"primary_scene": "natural landscape"}
        }
        
        summary = engine._generate_image_summary(image_analysis)
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "sunset" in summary.lower() or "mountain" in summary.lower()
        
        # Test text summary
        text_analysis = {
            "word_count": 50,
            "sentence_count": 3,
            "readability_score": 75.0
        }
        text = "This is a sample text for testing."
        
        summary = engine._generate_text_summary(text_analysis, text)
        assert isinstance(summary, str)
        assert "50 words" in summary
    
    @pytest.mark.asyncio
    async def test_text_embeddings_generation(self, engine):
        """Test text embeddings generation"""
        text = "This is a test sentence for embedding generation."
        
        embeddings = await engine._generate_text_embeddings(text)
        
        assert isinstance(embeddings, list)
        assert len(embeddings) > 0
        assert all(isinstance(x, float) for x in embeddings)
    
    @pytest.mark.asyncio
    async def test_text_analysis(self, engine):
        """Test text analysis functionality"""
        text = "This is a sample text. It has multiple sentences. The analysis should work correctly."
        
        analysis = await engine._analyze_text(text)
        
        assert isinstance(analysis, dict)
        assert "word_count" in analysis
        assert "sentence_count" in analysis
        assert "avg_word_length" in analysis
        assert "readability_score" in analysis
        
        assert analysis["word_count"] > 0
        assert analysis["sentence_count"] >= 3
        assert analysis["readability_score"] >= 0
    
    def test_readability_calculation(self, engine):
        """Test readability score calculation"""
        # Simple text
        simple_text = "This is easy. Short words. Simple sentences."
        score1 = engine._calculate_readability(simple_text)
        
        # Complex text
        complex_text = "This is an extraordinarily complicated sentence with numerous multisyllabic words and complex grammatical structures that significantly increase the difficulty of comprehension."
        score2 = engine._calculate_readability(complex_text)
        
        assert isinstance(score1, float)
        assert isinstance(score2, float)
        assert 0 <= score1 <= 100
        assert 0 <= score2 <= 100
        # Simple text should have higher readability score
        assert score1 > score2
    
    @pytest.mark.asyncio
    async def test_text_summarization(self, engine):
        """Test text summarization"""
        long_text = """
        Artificial intelligence is a rapidly growing field. It encompasses many different technologies.
        Machine learning is a subset of AI. Deep learning is a subset of machine learning.
        Natural language processing helps computers understand human language.
        Computer vision enables machines to interpret visual information.
        These technologies are transforming many industries.
        """
        
        summary_result = await engine._summarize_text(long_text)
        
        assert isinstance(summary_result, dict)
        assert "summary" in summary_result
        assert "key_points" in summary_result
        
        assert isinstance(summary_result["summary"], str)
        assert isinstance(summary_result["key_points"], list)
        assert len(summary_result["summary"]) > 0
        assert len(summary_result["key_points"]) > 0

class TestPreprocessors:
    """Test preprocessing pipelines"""
    
    def test_image_preprocessor(self):
        """Test image preprocessing"""
        preprocessor = ImagePreprocessor()
        
        # Create test image
        image = Image.new('RGB', (300, 200), color='blue')
        
        # Test CLIP preprocessing
        clip_tensor = preprocessor.preprocess_for_clip(image)
        assert clip_tensor.shape == (3, 224, 224)
        
        # Test ViT preprocessing
        vit_tensor = preprocessor.preprocess_for_vit(image)
        assert vit_tensor.shape == (3, 224, 224)
        
        # Test image enhancement
        enhanced = preprocessor.enhance_image(image, brightness=1.2, contrast=1.1)
        assert enhanced.size == image.size
        
        # Test image resizing
        resized = preprocessor.resize_image(image, (224, 224))
        assert resized.size == (224, 224)
    
    def test_audio_preprocessor(self):
        """Test audio preprocessing"""
        preprocessor = AudioPreprocessor(target_sr=16000)
        
        # Test with mock audio data
        mock_audio = np.random.randn(16000)  # 1 second of audio
        
        # Test volume normalization
        normalized = preprocessor.normalize_volume(mock_audio)
        assert normalized.shape == mock_audio.shape
        
        # Test silence removal
        trimmed = preprocessor.remove_silence(mock_audio, 16000)
        assert isinstance(trimmed, np.ndarray)
    
    def test_video_preprocessor(self):
        """Test video preprocessing"""
        preprocessor = VideoPreprocessor()
        
        # Test frame resizing
        mock_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        resized = preprocessor.resize_frame(mock_frame, (224, 224))
        assert resized.shape == (224, 224, 3)
    
    def test_text_preprocessor(self):
        """Test text preprocessing"""
        preprocessor = TextPreprocessor()
        
        # Test text cleaning
        dirty_text = "  This   has   extra   spaces  "
        clean_text = preprocessor.clean_text(dirty_text)
        assert clean_text == "This has extra spaces"
        
        # Test text truncation
        long_text = "word " * 1000
        truncated = preprocessor.truncate_text(long_text, max_length=100)
        assert len(truncated) <= 100
        
        # Test text chunking
        text = "word " * 1000
        chunks = preprocessor.split_into_chunks(text, chunk_size=100, overlap=10)
        assert len(chunks) > 1
        assert all(len(chunk.split()) <= 100 for chunk in chunks)

# Integration tests
class TestIntegration:
    """Integration tests for the complete system"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_text_processing(self):
        """Test complete text processing pipeline"""
        engine = MultimodalAIEngine(device="cpu")
        
        text = """
        The field of artificial intelligence has seen remarkable progress in recent years.
        Machine learning algorithms can now process vast amounts of data and identify
        complex patterns. Deep learning models have achieved human-level performance
        in many tasks including image recognition, natural language processing, and
        game playing. These advances are transforming industries and creating new
        opportunities for innovation.
        """
        
        # Test comprehensive processing
        result = await engine.process_text(text, task="comprehensive")
        
        # Verify all components are working
        assert result["content_type"] == "text"
        assert "embeddings" in result
        assert "analysis" in result
        assert "summary" in result
        assert "detected_concepts" in result
        
        # Verify embeddings
        embeddings = result["embeddings"]["sentence_transformer"]
        assert len(embeddings) > 0
        assert all(isinstance(x, float) for x in embeddings)
        
        # Verify analysis
        analysis = result["analysis"]
        assert analysis["word_count"] > 50
        assert analysis["sentence_count"] >= 4
        
        # Verify concepts include relevant terms
        concepts = result["detected_concepts"]
        ai_related = any(
            term in " ".join(concepts).lower() 
            for term in ["artificial", "intelligence", "machine", "learning", "deep"]
        )
        assert ai_related

if __name__ == "__main__":
    # Run basic tests
    print("🧪 Running Multimodal AI Engine Tests")
    print("=" * 50)
    
    # Test engine initialization
    try:
        engine = MultimodalAIEngine(device="cpu")
        print("✅ Engine initialization: PASSED")
    except Exception as e:
        print(f"❌ Engine initialization: FAILED - {str(e)}")
    
    # Test model info
    try:
        info = engine.get_model_info()
        print("✅ Model info retrieval: PASSED")
        print(f"   Models loaded: {', '.join(info['models_loaded'])}")
    except Exception as e:
        print(f"❌ Model info retrieval: FAILED - {str(e)}")
    
    # Test text processing
    try:
        async def test_text():
            text = "This is a test of the multimodal AI engine text processing capabilities."
            result = await engine.process_text(text, task="comprehensive")
            return result
        
        result = asyncio.run(test_text())
        print("✅ Text processing: PASSED")
        print(f"   Summary: {result['summary']}")
        print(f"   Concepts: {', '.join(result['detected_concepts'][:5])}")
    except Exception as e:
        print(f"❌ Text processing: FAILED - {str(e)}")
    
    print("\n🎉 Basic tests completed!")
    print("Run 'pytest test_multimodal_engine.py -v' for comprehensive testing")