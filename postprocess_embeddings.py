#!/usr/bin/env python3
"""
Process Essentia embeddings and create 2D UMAP visualization.
"""
import json
import os
from pathlib import Path
import numpy as np
from umap import UMAP


def load_embeddings(embeddings_dir):
    """Load all JSON embedding files and extract filenames and embeddings."""
    embeddings_dir = Path(embeddings_dir)
    filenames = []
    embeddings = []
    
    # Get all JSON files
    json_files = sorted(embeddings_dir.glob("*.json"))
    
    print(f"Found {len(json_files)} JSON files")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                
            original_file_name = data.get('original_file_name')
            embedding = data.get('embedding')
            
            if original_file_name and embedding:
                filenames.append(original_file_name)
                embeddings.append(embedding)
            else:
                print(f"Warning: Missing data in {json_file.name}")
                
        except Exception as e:
            print(f"Error loading {json_file.name}: {e}")
    
    return filenames, embeddings


def create_2d_embeddings(embeddings):
    """Create 2D embeddings using UMAP."""
    print(f"Creating 2D embeddings from {len(embeddings)} vectors...")
    
    # Convert to numpy array
    embeddings_array = np.array(embeddings)
    print(f"Embedding shape: {embeddings_array.shape}")
    
    # Create UMAP reducer
    reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    
    # Fit and transform
    embeddings_2d = reducer.fit_transform(embeddings_array)
    
    print(f"2D embedding shape: {embeddings_2d.shape}")
    
    return embeddings_2d


def save_2d_embeddings(filenames, embeddings_2d, output_file):
    """Save 2D embeddings with filenames to JSON."""
    print(f"Saving 2D embeddings to {output_file}...")
    
    # Create parent directory if it doesn't exist
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    data = []
    for filename, (x, y) in zip(filenames, embeddings_2d):
        data.append({
            "filename": filename,
            "x": float(x),
            "y": float(y)
        })
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved {len(data)} embeddings to {output_file}")


def compute_similar_embeddings(embeddings, top_k=10):
    """Compute the top_k most similar embeddings for each embedding using cosine similarity."""
    print(f"Computing {top_k} most similar embeddings for each of {len(embeddings)} embeddings...")
    
    # Convert to numpy array
    embeddings_array = np.array(embeddings)
    
    # Normalize embeddings for cosine similarity
    norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
    normalized_embeddings = embeddings_array / (norms + 1e-8)  # Add small epsilon to avoid division by zero
    
    # Compute cosine similarity matrix (dot product of normalized vectors)
    similarity_matrix = np.dot(normalized_embeddings, normalized_embeddings.T)
    
    # For each embedding, find top_k most similar (excluding itself)
    similar_indices = []
    for i in range(len(embeddings)):
        # Get similarities for this embedding
        similarities = similarity_matrix[i].copy()
        
        # Set self-similarity to -1 to exclude it
        similarities[i] = -1
        
        # Get indices of top_k most similar
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_indices.append([int(idx) for idx in top_indices])
    
    print(f"Computed similar embeddings for {len(similar_indices)} embeddings")
    return similar_indices


def save_similar_indices(filenames, similar_indices, output_file):
    """Save similar embedding indices to JSON."""
    print(f"Saving similar embedding indices to {output_file}...")
    
    # Create parent directory if it doesn't exist
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    data = []
    for filename, indices in zip(filenames, similar_indices):
        data.append({
            "filename": filename,
            "similar_indices": indices
        })
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved similar indices for {len(data)} embeddings to {output_file}")


def main():
    """Main processing function."""
    essentia_embeddings_dir = Path("essentia_embeddings")
    
    # Get all subdirectories in essentia_embeddings
    subdirs = [d for d in essentia_embeddings_dir.iterdir() if d.is_dir()]
    
    if not subdirs:
        print("No subdirectories found in essentia_embeddings!")
        return
    
    print(f"Found {len(subdirs)} subdirectories to process")
    
    # Process each subdirectory
    for embeddings_dir in subdirs:
        subdir_name = embeddings_dir.name
        print(f"\n{'='*60}")
        print(f"Processing: {subdir_name}")
        print(f"{'='*60}")
        
        output_file = Path(f"embeddings_2d/{subdir_name}.json")
        similar_indices_file = Path(f"similar_indices/{subdir_name}.json")
        
        # Step 1 & 2: Load embeddings
        filenames, embeddings = load_embeddings(embeddings_dir)
        
        if not embeddings:
            print(f"No embeddings found in {subdir_name}!")
            continue
        
        # Step 3 & 4: Create 2D embeddings with UMAP
        embeddings_2d = create_2d_embeddings(embeddings)
        
        # Step 5: Save to JSON
        save_2d_embeddings(filenames, embeddings_2d, output_file)
        
        # Step 6: Compute similar embeddings
        similar_indices = compute_similar_embeddings(embeddings, top_k=10)
        
        # Step 7: Save similar indices to JSON
        save_similar_indices(filenames, similar_indices, similar_indices_file)
        
        print(f"Completed processing {subdir_name}")
    
    print("\n" + "="*60)
    print("Done processing all subdirectories!")


if __name__ == "__main__":
    main()

