#!/usr/bin/env python3
"""
Extract BPM and key from audio files using Essentia and save to a single JSON file.
"""

import json
from pathlib import Path
from tqdm import tqdm
from essentia.standard import MonoLoader, RhythmExtractor2013, KeyExtractor

# Supported audio file extensions
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma'}

# Configuration
MUSIC_DIR = "audio"
OUTPUT_FILE = "bpm_key.json"
SAMPLE_RATE = 44100  # Higher sample rate for better BPM/key detection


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


def extract_bpm_key(audio_path):
    """Extract BPM and key from a single audio file."""
    try:
        # Load audio
        loader = MonoLoader(filename=str(audio_path), sampleRate=SAMPLE_RATE, resampleQuality=4)
        audio = loader()
        
        # Extract BPM
        rhythm_extractor = RhythmExtractor2013()
        bpm, beats, beats_confidence, _, _ = rhythm_extractor(audio)
        
        # Extract key
        key_extractor = KeyExtractor()
        key, scale, strength = key_extractor(audio)
        
        return {
            "bpm": float(bpm),
            "key": key,
            "scale": scale,
            "key_strength": float(strength),
            "beats_confidence": float(beats_confidence) if beats_confidence is not None else None
        }
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def main():
    """Main function to extract BPM and key from all audio files."""
    music_dir = Path(MUSIC_DIR)
    output_file = Path(OUTPUT_FILE)
    
    # Check if music directory exists
    if not music_dir.exists():
        print(f"Error: Music directory not found at {music_dir.absolute()}")
        print(f"Please ensure {MUSIC_DIR} is in the current directory")
        return
    
    # Find all audio files
    print(f"Scanning for audio files in {music_dir}...")
    audio_files = find_audio_files(music_dir)
    
    if not audio_files:
        print(f"No audio files found in {music_dir}")
        return
    
    print(f"Found {len(audio_files)} audio files")
    
    # Load existing data if output file exists
    existing_data = {}
    if output_file.exists():
        try:
            with open(output_file, 'r') as f:
                existing_data = {item['filename']: item for item in json.load(f)}
            print(f"Loaded {len(existing_data)} existing entries from {output_file}")
        except Exception as e:
            print(f"Warning: Could not load existing data: {e}")
            existing_data = {}
    
    # Process each file
    results = []
    successful = 0
    failed = 0
    skipped = 0
    
    for audio_file in tqdm(audio_files, desc="Extracting BPM and key"):
        audio_path_obj = Path(audio_file)
        filename = audio_path_obj.name
        
        # Check if already processed
        if filename in existing_data:
            results.append(existing_data[filename])
            skipped += 1
            continue
        
        # Extract BPM and key
        data = extract_bpm_key(audio_file)
        
        if data:
            result = {
                "filename": filename,
                "bpm": data["bpm"],
                "key": data["key"],
                "scale": data["scale"],
                "key_strength": data["key_strength"],
                "beats_confidence": data["beats_confidence"]
            }
            results.append(result)
            successful += 1
        else:
            failed += 1
            tqdm.write(f"Failed to process: {audio_file}")
    
    # Save results to JSON
    print(f"\nSaving results to {output_file}...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"BPM and key extraction complete!")
    print(f"Successful: {successful}")
    print(f"Skipped (already processed): {skipped}")
    print(f"Failed: {failed}")
    print(f"Total entries: {len(results)}")
    print(f"Output file: {output_file.absolute()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()



