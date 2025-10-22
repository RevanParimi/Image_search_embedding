"""
AI-Powered Explanation Generator for Image Search Results
"""
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration


class ExplanationGenerator:
    def _init_(self, model_name="Salesforce/blip-image-captioning-base", device=None):
        """
        Initialize BLIP model for generating image explanations
        
        Args:
            model_name: HuggingFace model name
            device: torch device (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading BLIP model on {self.device}...")
        
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def generate_caption(self, image_path):
        """
        Generate a descriptive caption for an image
        
        Args:
            image_path: Path to image file
            
        Returns:
            String caption describing the image
        """
        try:
            image = Image.open(image_path).convert('RGB')
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=50)
                
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            return caption
            
        except Exception as e:
            print(f"Error generating caption for {image_path}: {e}")
            return "Unable to generate description"
    
    def explain_match(self, image_path, query, similarity_score):
        """
        Generate explanation for why an image matches a query
        
        Args:
            image_path: Path to the matched image
            query: Original search query
            similarity_score: Similarity score between query and image
            
        Returns:
            Dictionary with explanation details
        """
        # Generate image caption
        caption = self.generate_caption(image_path)
        
        # Create structured explanation
        explanation = {
            "image_path": image_path,
            "query": query,
            "similarity_score": round(similarity_score, 3),
            "description": caption,
            "explanation": self._format_explanation(query, caption, similarity_score)
        }
        
        return explanation
    
    def _format_explanation(self, query, caption, score):
        """
        Format a user-friendly explanation
        
        Args:
            query: Search query
            caption: Image description
            score: Similarity score
            
        Returns:
            Formatted explanation string
        """
        confidence = "high" if score > 0.3 else "moderate" if score > 0.2 else "low"
        
        explanation = (
            f"This image matches your query '{query}' with {confidence} confidence "
            f"(score: {score:.3f}). "
            f"The image shows: {caption}. "
            f"The visual elements in this image align with the semantic meaning of your search."
        )
        
        return explanation
    
    def batch_explain(self, results, query):
        """
        Generate explanations for multiple search results
        
        Args:
            results: List of (image_path, score) tuples from search
            query: Original search query
            
        Returns:
            List of explanation dictionaries
        """
        explanations = []
        
        for image_path, score in results:
            explanation = self.explain_match(image_path, query, score)
            explanations.append(explanation)
            
        return explanations