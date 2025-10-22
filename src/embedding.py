"""
Image and Text Embedding Generation using CLIP
"""
import torch
import clip
from PIL import Image
import numpy as np


class EmbeddingGenerator:
    def __init__(self, model_name="ViT-B/32", device=None):
        """
        Initialize CLIP model for generating embeddings
        
        Args:
            model_name: CLIP model variant (default: ViT-B/32)
            device: torch device (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading CLIP model on {self.device}...")
        self.model, self.preprocess_fn = clip.load(model_name, device=self.device)
        self.model.eval()
        
    def generate_image_embedding(self, image_path):
        """
        Generate embedding for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            numpy array of shape (512,) - normalized embedding
        """
        try:
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess_fn(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model.encode_image(image_input)
                # Normalize embedding
                embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                
            return embedding.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def generate_text_embedding(self, text):
        """
        Generate embedding for text query
        
        Args:
            text: Search query string
            
        Returns:
            numpy array of shape (512,) - normalized embedding
        """
        text_input = clip.tokenize([text]).to(self.device)
        
        with torch.no_grad():
            embedding = self.model.encode_text(text_input)
            # Normalize embedding
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            
        return embedding.cpu().numpy().flatten()
    
    def generate_batch_embeddings(self, image_paths, batch_size=32):
        """
        Generate embeddings for multiple images efficiently
        
        Args:
            image_paths: List of image file paths
            batch_size: Number of images to process at once
            
        Returns:
            numpy array of shape (N, 512) where N is number of images
        """
        embeddings = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_embeddings = []
            
            for path in batch_paths:
                emb = self.generate_image_embedding(path)
                if emb is not None:
                    batch_embeddings.append(emb)
            
            if batch_embeddings:
                embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)