"""
Generate and save embeddings for all images in the dataset
Run this once after downloading images
"""
import os
import sys
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embedding import EmbeddingGenerator


def generate_embeddings(
    images_dir="data/images",
    output_dir="data/embeddings",
    batch_size=32
):
    """
    Generate embeddings for all images and save to disk
    
    Args:
        images_dir: Directory containing downloaded images
        output_dir: Directory to save embeddings
        batch_size: Number of images to process at once
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get all image paths
    image_paths = sorted([
        os.path.join(images_dir, f) 
        for f in os.listdir(images_dir) 
        if f.endswith(('.jpg', '.jpeg', '.png'))
    ])
    
    if not image_paths:
        print(f"No images found in {images_dir}")
        return
    
    print(f"Found {len(image_paths)} images")
    
    # Initialize embedding generator
    generator = EmbeddingGenerator()
    
    # Generate embeddings
    print("\nGenerating embeddings...")
    all_embeddings = []
    valid_paths = []
    
    for img_path in tqdm(image_paths):
        embedding = generator.generate_image_embedding(img_path)
        if embedding is not None:
            all_embeddings.append(embedding)
            valid_paths.append(img_path)
    
    # Convert to numpy array
    embeddings_array = np.array(all_embeddings)
    print(all_embeddings)
    
    # Save embeddings
    embeddings_path = os.path.join(output_dir, "image_embeddings.npy")
    np.save(embeddings_path, embeddings_array)
    print(f"\nSaved embeddings to {embeddings_path}")
    print(f"Shape: {embeddings_array.shape}")
    
    # Save image paths mapping
    paths_file = os.path.join(output_dir, "image_paths.json")
    with open(paths_file, 'w') as f:
        json.dump(valid_paths, f, indent=2)
    print(f"Saved image paths to {paths_file}")
    print("Revan - ", output_dir, len(valid_paths), images_dir)
    # Save metadata
    metadata = {
        "total_images": len(valid_paths),
        "embedding_dim": embeddings_array.shape[1],
        "model": "ViT-B/32",
        "images_dir": images_dir
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_file}")
    
    print("\n ✓ Embedding generation complete!")


if __name__ == "__main__":
    # Check if images directory exists
    if not os.path.exists("data/images"):
        print("Error: data/images directory not found!")
        print("Please run download_images.py first")
        sys.exit(1)
    
    generate_embeddings()