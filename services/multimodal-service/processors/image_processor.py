import torch
import clip
from PIL import Image
import cv2
import numpy as np
from transformers import BlipProcessor, BlipForConditionalGeneration
import os

class ImageProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load CLIP model for embeddings
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # Load BLIP model for image captioning
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
    async def process(self, file_path: str, task: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        image = Image.open(file_path).convert('RGB')
        
        if task == "extract_features" or task == "embeddings":
            return await self._extract_embeddings(image)
        elif task == "caption":
            return await self._generate_caption(image)
        elif task == "object_detection":
            return await self._detect_objects(image)
        elif task == "analyze":
            return await self._analyze_image(image)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _extract_embeddings(self, image: Image.Image):
        # CLIP embeddings
        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_input)
            embeddings = image_features.cpu().numpy().flatten().tolist()
        
        return {
            "output": {
                "embeddings_shape": len(embeddings),
                "model": "CLIP ViT-B/32"
            },
            "embeddings": embeddings
        }
    
    async def _generate_caption(self, image: Image.Image):
        inputs = self.blip_processor(image, return_tensors="pt")
        
        with torch.no_grad():
            out = self.blip_model.generate(**inputs, max_length=50)
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
        
        return {
            "output": {
                "caption": caption,
                "model": "BLIP"
            }
        }
    
    async def _detect_objects(self, image: Image.Image):
        # Simple object detection using OpenCV (for demo)
        # In production, you'd use YOLO, DETR, or similar
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Detect edges as a simple object detection proxy
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        objects = []
        for i, contour in enumerate(contours[:10]):  # Limit to top 10
            x, y, w, h = cv2.boundingRect(contour)
            if w > 20 and h > 20:  # Filter small objects
                objects.append({
                    "id": i,
                    "bbox": [x, y, w, h],
                    "confidence": 0.8,  # Mock confidence
                    "class": "object"
                })
        
        return {
            "output": {
                "objects": objects,
                "total_objects": len(objects),
                "model": "OpenCV Edge Detection"
            }
        }
    
    async def _analyze_image(self, image: Image.Image):
        # Comprehensive analysis combining multiple tasks
        embeddings_result = await self._extract_embeddings(image)
        caption_result = await self._generate_caption(image)
        objects_result = await self._detect_objects(image)
        
        # Basic image properties
        width, height = image.size
        
        return {
            "output": {
                "dimensions": {"width": width, "height": height},
                "caption": caption_result["output"]["caption"],
                "objects_detected": len(objects_result["output"]["objects"]),
                "has_embeddings": True
            },
            "embeddings": embeddings_result["embeddings"]
        }