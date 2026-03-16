import torch
import torch.nn as nn
from torchvision import transforms, models
import clip
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    DetrImageProcessor, DetrForObjectDetection,
    ViTImageProcessor, ViTForImageClassification
)
import os
from typing import Dict, Any, List, Tuple
import json

class AdvancedImageProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load models
        self._load_models()
        
        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _load_models(self):
        """Load all required models"""
        
        # CLIP for embeddings and zero-shot classification
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # BLIP for image captioning
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
        # DETR for object detection
        self.detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        self.detr_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
        
        # ViT for image classification
        self.vit_processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        self.vit_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
        
        # ResNet for feature extraction
        self.resnet = models.resnet50(pretrained=True)
        self.resnet.eval()
        
        print("All models loaded successfully")
    
    async def process(self, file_path: str, task: str) -> Dict[str, Any]:
        """Main processing function"""
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        image = Image.open(file_path).convert('RGB')
        
        if task == "comprehensive_analysis":
            return await self._comprehensive_analysis(image)
        elif task == "object_detection":
            return await self._advanced_object_detection(image)
        elif task == "scene_understanding":
            return await self._scene_understanding(image)
        elif task == "visual_question_answering":
            return await self._visual_qa(image, "What is in this image?")
        elif task == "style_analysis":
            return await self._style_analysis(image)
        elif task == "color_analysis":
            return await self._color_analysis(image)
        elif task == "composition_analysis":
            return await self._composition_analysis(image)
        elif task == "similarity_search":
            return await self._extract_similarity_features(image)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _comprehensive_analysis(self, image: Image.Image) -> Dict[str, Any]:
        """Comprehensive image analysis combining multiple models"""
        
        results = {}
        
        # Basic image properties
        width, height = image.size
        results["image_properties"] = {
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "total_pixels": width * height,
            "format": image.format or "Unknown"
        }
        
        # Generate caption
        caption_result = await self._generate_advanced_caption(image)
        results["caption"] = caption_result
        
        # Object detection
        objects_result = await self._advanced_object_detection(image)
        results["objects"] = objects_result["output"]
        
        # Scene classification
        scene_result = await self._classify_scene(image)
        results["scene"] = scene_result
        
        # Color analysis
        color_result = await self._color_analysis(image)
        results["colors"] = color_result["output"]
        
        # Style analysis
        style_result = await self._style_analysis(image)
        results["style"] = style_result["output"]
        
        # Extract embeddings
        embeddings_result = await self._extract_clip_embeddings(image)
        
        return {
            "output": results,
            "embeddings": embeddings_result["embeddings"]
        }
    
    async def _generate_advanced_caption(self, image: Image.Image) -> Dict[str, Any]:
        """Generate detailed image captions"""
        
        # BLIP caption
        inputs = self.blip_processor(image, return_tensors="pt")
        with torch.no_grad():
            out = self.blip_model.generate(**inputs, max_length=100, num_beams=5)
            blip_caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
        
        # CLIP-based descriptive analysis
        clip_descriptions = await self._clip_describe_image(image)
        
        return {
            "primary_caption": blip_caption,
            "detailed_descriptions": clip_descriptions,
            "caption_confidence": 0.85  # Mock confidence score
        }
    
    async def _clip_describe_image(self, image: Image.Image) -> List[Dict[str, Any]]:
        """Use CLIP for zero-shot image description"""
        
        # Predefined categories for description
        categories = {
            "objects": ["person", "car", "building", "tree", "animal", "food", "furniture", "electronics"],
            "activities": ["walking", "running", "sitting", "eating", "working", "playing", "sleeping"],
            "settings": ["indoor", "outdoor", "urban", "rural", "beach", "mountain", "office", "home"],
            "weather": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
            "time": ["morning", "afternoon", "evening", "night"]
        }
        
        descriptions = []
        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        
        for category, items in categories.items():
            text_inputs = torch.cat([clip.tokenize(f"a photo of {item}") for item in items]).to(self.device)
            
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_input)
                text_features = self.clip_model.encode_text(text_inputs)
                
                # Calculate similarities
                similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                
                # Get top matches
                top_matches = similarities[0].topk(3)
                
                category_results = []
                for i, (score, idx) in enumerate(zip(top_matches.values, top_matches.indices)):
                    if score > 0.1:  # Threshold for relevance
                        category_results.append({
                            "item": items[idx],
                            "confidence": float(score)
                        })
                
                if category_results:
                    descriptions.append({
                        "category": category,
                        "matches": category_results
                    })
        
        return descriptions
    
    async def _advanced_object_detection(self, image: Image.Image) -> Dict[str, Any]:
        """Advanced object detection using DETR"""
        
        inputs = self.detr_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.detr_model(**inputs)
        
        # Convert outputs to COCO API format
        target_sizes = torch.tensor([image.size[::-1]])
        results = self.detr_processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=0.5
        )[0]
        
        objects = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box = [round(i, 2) for i in box.tolist()]
            objects.append({
                "label": self.detr_model.config.id2label[label.item()],
                "confidence": round(score.item(), 3),
                "bbox": box,  # [x_min, y_min, x_max, y_max]
                "area": (box[2] - box[0]) * (box[3] - box[1])
            })
        
        # Sort by confidence
        objects.sort(key=lambda x: x["confidence"], reverse=True)
        
        return {
            "output": {
                "objects_detected": len(objects),
                "objects": objects,
                "detection_model": "DETR ResNet-50"
            }
        }
    
    async def _classify_scene(self, image: Image.Image) -> Dict[str, Any]:
        """Classify the scene/setting of the image"""
        
        inputs = self.vit_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.vit_model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get top 5 predictions
        top5_predictions = torch.topk(predictions, 5)
        
        scene_predictions = []
        for i in range(5):
            class_id = top5_predictions.indices[0][i].item()
            confidence = top5_predictions.values[0][i].item()
            class_name = self.vit_model.config.id2label[class_id]
            
            scene_predictions.append({
                "scene": class_name,
                "confidence": round(confidence, 4)
            })
        
        return {
            "primary_scene": scene_predictions[0]["scene"],
            "all_predictions": scene_predictions,
            "model": "ViT-Base"
        }
    
    async def _color_analysis(self, image: Image.Image) -> Dict[str, Any]:
        """Analyze color composition of the image"""
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Dominant colors using K-means
        dominant_colors = self._extract_dominant_colors(img_array, k=5)
        
        # Color statistics
        color_stats = {
            "mean_rgb": np.mean(img_array, axis=(0, 1)).tolist(),
            "std_rgb": np.std(img_array, axis=(0, 1)).tolist(),
            "brightness": float(np.mean(img_array)),
            "contrast": float(np.std(img_array))
        }
        
        # Color harmony analysis
        harmony = self._analyze_color_harmony(dominant_colors)
        
        return {
            "output": {
                "dominant_colors": dominant_colors,
                "color_statistics": color_stats,
                "color_harmony": harmony,
                "color_temperature": self._estimate_color_temperature(img_array)
            }
        }
    
    def _extract_dominant_colors(self, img_array: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """Extract dominant colors using K-means clustering"""
        
        from sklearn.cluster import KMeans
        
        # Reshape image to be a list of pixels
        pixels = img_array.reshape(-1, 3)
        
        # Apply K-means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(pixels)
        
        # Get colors and their percentages
        colors = kmeans.cluster_centers_.astype(int)
        labels = kmeans.labels_
        
        # Calculate percentages
        unique, counts = np.unique(labels, return_counts=True)
        percentages = counts / len(labels) * 100
        
        dominant_colors = []
        for i, (color, percentage) in enumerate(zip(colors, percentages)):
            dominant_colors.append({
                "rank": i + 1,
                "rgb": color.tolist(),
                "hex": "#{:02x}{:02x}{:02x}".format(color[0], color[1], color[2]),
                "percentage": round(percentage, 2)
            })
        
        # Sort by percentage
        dominant_colors.sort(key=lambda x: x["percentage"], reverse=True)
        
        return dominant_colors
    
    def _analyze_color_harmony(self, dominant_colors: List[Dict]) -> Dict[str, Any]:
        """Analyze color harmony in the image"""
        
        if len(dominant_colors) < 2:
            return {"harmony_type": "monochromatic", "harmony_score": 1.0}
        
        # Convert RGB to HSV for better color analysis
        hsv_colors = []
        for color in dominant_colors[:3]:  # Top 3 colors
            rgb = np.array(color["rgb"]).reshape(1, 1, 3).astype(np.uint8)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
            hsv_colors.append(hsv)
        
        # Analyze hue relationships
        hues = [hsv[0] for hsv in hsv_colors]
        hue_differences = [abs(hues[i] - hues[i+1]) for i in range(len(hues)-1)]
        
        # Determine harmony type
        avg_hue_diff = np.mean(hue_differences)
        
        if avg_hue_diff < 30:
            harmony_type = "analogous"
            harmony_score = 0.9
        elif 150 < avg_hue_diff < 210:
            harmony_type = "complementary"
            harmony_score = 0.8
        elif 90 < avg_hue_diff < 150:
            harmony_type = "triadic"
            harmony_score = 0.7
        else:
            harmony_type = "complex"
            harmony_score = 0.6
        
        return {
            "harmony_type": harmony_type,
            "harmony_score": harmony_score,
            "hue_distribution": hues
        }
    
    def _estimate_color_temperature(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Estimate color temperature of the image"""
        
        # Calculate average RGB values
        avg_rgb = np.mean(img_array, axis=(0, 1))
        
        # Simple color temperature estimation
        r, g, b = avg_rgb
        
        if b > r and b > g:
            temperature = "cool"
            kelvin_estimate = 6500 + (b - max(r, g)) * 20
        elif r > b and r > g:
            temperature = "warm"
            kelvin_estimate = 3000 + (r - max(b, g)) * 15
        else:
            temperature = "neutral"
            kelvin_estimate = 5000
        
        return {
            "temperature_category": temperature,
            "estimated_kelvin": int(kelvin_estimate),
            "rgb_balance": {
                "red_dominance": float(r / 255),
                "green_dominance": float(g / 255),
                "blue_dominance": float(b / 255)
            }
        }
    
    async def _style_analysis(self, image: Image.Image) -> Dict[str, Any]:
        """Analyze artistic style and aesthetic properties"""
        
        # Convert to numpy for analysis
        img_array = np.array(image)
        
        # Texture analysis
        texture_score = self._analyze_texture(img_array)
        
        # Edge density (indicates detail level)
        edge_density = self._calculate_edge_density(img_array)
        
        # Saturation analysis
        saturation_analysis = self._analyze_saturation(img_array)
        
        # Composition analysis
        composition = self._analyze_composition(img_array)
        
        return {
            "output": {
                "texture_complexity": texture_score,
                "edge_density": edge_density,
                "saturation_profile": saturation_analysis,
                "composition_analysis": composition,
                "estimated_style": self._estimate_artistic_style(texture_score, edge_density, saturation_analysis)
            }
        }
    
    def _analyze_texture(self, img_array: np.ndarray) -> float:
        """Analyze texture complexity using local binary patterns"""
        
        # Convert to grayscale
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Calculate local standard deviation as texture measure
        kernel = np.ones((9, 9), np.float32) / 81
        mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        texture = np.sqrt(sqr_mean - mean**2)
        
        return float(np.mean(texture))
    
    def _calculate_edge_density(self, img_array: np.ndarray) -> float:
        """Calculate edge density using Canny edge detection"""
        
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        return float(edge_density)
    
    def _analyze_saturation(self, img_array: np.ndarray) -> Dict[str, float]:
        """Analyze color saturation properties"""
        
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        
        return {
            "mean_saturation": float(np.mean(saturation)),
            "saturation_std": float(np.std(saturation)),
            "high_saturation_ratio": float(np.sum(saturation > 200) / saturation.size)
        }
    
    def _analyze_composition(self, img_array: np.ndarray) -> Dict[str, Any]:
        """Analyze image composition"""
        
        height, width = img_array.shape[:2]
        
        # Rule of thirds analysis
        third_h, third_w = height // 3, width // 3
        
        # Calculate brightness in each third
        brightness_grid = []
        for i in range(3):
            row = []
            for j in range(3):
                region = img_array[i*third_h:(i+1)*third_h, j*third_w:(j+1)*third_w]
                brightness = np.mean(region)
                row.append(float(brightness))
            brightness_grid.append(row)
        
        # Center focus analysis
        center_region = img_array[third_h:2*third_h, third_w:2*third_w]
        center_brightness = np.mean(center_region)
        edge_brightness = np.mean([
            np.mean(img_array[:third_h, :]),  # Top
            np.mean(img_array[2*third_h:, :]),  # Bottom
            np.mean(img_array[:, :third_w]),  # Left
            np.mean(img_array[:, 2*third_w:])  # Right
        ])
        
        return {
            "brightness_grid": brightness_grid,
            "center_focus_ratio": float(center_brightness / max(edge_brightness, 1)),
            "composition_balance": float(np.std(brightness_grid))
        }
    
    def _estimate_artistic_style(self, texture: float, edge_density: float, saturation: Dict) -> str:
        """Estimate artistic style based on image properties"""
        
        if edge_density > 0.1 and texture > 50:
            return "detailed/realistic"
        elif saturation["mean_saturation"] > 150 and saturation["high_saturation_ratio"] > 0.3:
            return "vibrant/pop_art"
        elif edge_density < 0.05 and texture < 30:
            return "minimalist/abstract"
        elif saturation["mean_saturation"] < 100:
            return "muted/vintage"
        else:
            return "balanced/natural"
    
    async def _extract_clip_embeddings(self, image: Image.Image) -> Dict[str, Any]:
        """Extract CLIP embeddings for similarity search"""
        
        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_input)
            embeddings = image_features.cpu().numpy().flatten().tolist()
        
        return {
            "embeddings": embeddings,
            "embedding_model": "CLIP ViT-B/32",
            "embedding_dimension": len(embeddings)
        }
    
    async def _extract_similarity_features(self, image: Image.Image) -> Dict[str, Any]:
        """Extract features optimized for similarity search"""
        
        # CLIP embeddings
        clip_result = await self._extract_clip_embeddings(image)
        
        # ResNet features
        image_tensor = self.preprocess(image).unsqueeze(0)
        with torch.no_grad():
            resnet_features = self.resnet(image_tensor)
            resnet_embeddings = resnet_features.flatten().numpy().tolist()
        
        # Color histogram features
        img_array = np.array(image)
        color_hist = cv2.calcHist([img_array], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        color_features = color_hist.flatten().tolist()
        
        return {
            "output": {
                "clip_embeddings_dim": len(clip_result["embeddings"]),
                "resnet_features_dim": len(resnet_embeddings),
                "color_histogram_dim": len(color_features),
                "total_features": len(clip_result["embeddings"]) + len(resnet_embeddings) + len(color_features)
            },
            "embeddings": {
                "clip": clip_result["embeddings"],
                "resnet": resnet_embeddings,
                "color_histogram": color_features
            }
        }