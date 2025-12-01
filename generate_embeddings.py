#!/usr/bin/env python3
"""
Process audio files with Essentia Discogs EffNet models and save embeddings as JSON files.
Processes each model in the models/ folder and saves results to separate subfolders.
"""

import os
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from essentia.standard import MonoLoader, TensorflowPredictEffnetDiscogs

# Supported audio file extensions
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma'}

# Model configuration
MODELS_DIR = "models"
SAMPLE_RATE = 16000

def find_audio_files(music_dir):
    """Find all audio files in the given directory recursively."""
    audio_files = []
    music_path = Path(music_dir)
    
    if not music_path.exists():
        raise ValueError(f"Directory {music_dir} does not exist")
    
    for ext in AUDIO_EXTENSIONS:
        audio_files.extend(music_path.rglob(f"*{ext}"))
        audio_files.extend(music_path.rglob(f"*{ext.upper()}"))
    
    return sorted(audio_files)

def process_audio_with_essentia(model, audio_path, output_dir):
    """Process a single audio file with Essentia model and save embedding."""
    try:
        # Load audio using MonoLoader
        # Essentia MonoLoader handles resampling automatically
        loader = MonoLoader(filename=str(audio_path), sampleRate=SAMPLE_RATE, resampleQuality=4)
        audio = loader()
        
        # Get embeddings from the model
        embeddings = model(audio)
        
        # Convert to numpy array if not already
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
        
        # Average across time dimension to get fixed-size embedding
        # If embeddings is 2D [time_steps, embedding_dim], average across time (axis 0)
        # If embeddings is already 1D, use as is
        if len(embeddings.shape) > 1:
            embeddings = embeddings.mean(axis=0)
        
        # Create output filename matching the original audio filename (just .json extension)
        audio_path_obj = Path(audio_path)
        # Replace the original extension with .json
        output_filename = audio_path_obj.name.rsplit('.', 1)[0] + ".json"
        output_path = Path(output_dir) / output_filename
        
        # Prepare data for JSON
        embedding_data = {
            "original_file_path": str(audio_path),
            "original_file_name": audio_path_obj.name,
            "embedding_dim": len(embeddings),
            "sample_rate": SAMPLE_RATE,
            "embedding": embeddings.tolist()  # Convert to list for JSON
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(embedding_data, f, indent=2)
        
        return True
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return False

def find_model_files(models_dir):
    """Find all .pb model files in the models directory."""
    models_path = Path(models_dir)
    
    if not models_path.exists():
        raise ValueError(f"Models directory {models_dir} does not exist")
    
    model_files = list(models_path.glob("*.pb"))
    return sorted(model_files)

def process_model(model_path, music_dir, base_output_dir):
    """Process all audio files with a specific model."""
    # Create subfolder name based on model filename (without .pb extension)
    model_name = model_path.stem  # Gets filename without extension
    output_dir = base_output_dir / model_name
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Processing with model: {model_path.name}")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"{'='*60}")
    
    print("Loading Essentia Discogs EffNet model...")
    # Load model
    model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(model_path),
        output="PartitionedCall:1"
    )
    print(f"Model loaded from: {model_path.absolute()}")
    
    # Find all audio files
    print(f"Scanning for audio files in {music_dir}...")
    audio_files = find_audio_files(music_dir)
    
    if not audio_files:
        print(f"No audio files found in {music_dir}")
        return 0, 0
    
    print(f"Found {len(audio_files)} audio files")
    
    # Process each file with progress bar
    successful = 0
    failed = 0
    
    for audio_file in tqdm(audio_files, desc=f"Processing with {model_path.name}"):
        # Check if embedding already exists
        # Match the original filename (just .json extension)
        audio_path_obj = Path(audio_file)
        output_filename = audio_path_obj.name.rsplit('.', 1)[0] + ".json"
        output_path = output_dir / output_filename
        
        if output_path.exists():
            tqdm.write(f"Skipping {audio_file.name} (already processed)")
            successful += 1
            continue
        
        success = process_audio_with_essentia(model, audio_file, output_dir)
        
        if success:
            successful += 1
        else:
            failed += 1
            tqdm.write(f"Failed to process: {audio_file}")
    
    print(f"\nModel {model_path.name} processing complete!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Embeddings saved to: {output_dir.absolute()}")
    
    return successful, failed

def main():
    """Main function to process all audio files with all models."""
    music_dir = "audio"
    base_output_dir = Path("embeddings")
    models_dir = Path(MODELS_DIR)
    
    # Check if models directory exists
    if not models_dir.exists():
        print(f"Error: Models directory not found at {models_dir.absolute()}")
        print(f"Please ensure {MODELS_DIR} is in the current directory")
        return
    
    # Find all model files
    model_files = find_model_files(models_dir)
    
    if not model_files:
        print(f"No .pb model files found in {models_dir}")
        return
    
    print(f"Found {len(model_files)} model(s) to process:")
    for model_file in model_files:
        print(f"  - {model_file.name}")
    
    # Create base output directory
    base_output_dir.mkdir(exist_ok=True)
    
    # Process each model
    total_successful = 0
    total_failed = 0
    
    for model_path in model_files:
        successful, failed = process_model(model_path, music_dir, base_output_dir)
        total_successful += successful
        total_failed += failed
    
    print(f"\n{'='*60}")
    print(f"All models processing complete!")
    print(f"Total successful: {total_successful}")
    print(f"Total failed: {total_failed}")
    print(f"Base output directory: {base_output_dir.absolute()}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

