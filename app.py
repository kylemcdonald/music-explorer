#!/usr/bin/env python3
"""
Flask server for Music Explorer visualization.
"""
from flask import Flask, send_from_directory, jsonify, send_file, request
from pathlib import Path
import json

app = Flask(__name__, template_folder='templates')

# Directories
AUDIO_DIR = Path("audio")
EMBEDDINGS_DIR = Path("embeddings_2d")
SIMILAR_INDICES_DIR = Path("similar_indices")
BPM_KEY_FILE = Path("bpm_key.json")

# Default files
DEFAULT_EMBEDDINGS_FILE = "mert.json"
DEFAULT_SIMILAR_INDICES_FILE = "mert.json"


@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_file('templates/index.html')


@app.route('/api/embeddings/list')
def list_embeddings():
    """List all available embeddings files."""
    if not EMBEDDINGS_DIR.exists():
        return jsonify({"error": "Embeddings directory not found"}), 404
    
    files = []
    for file_path in EMBEDDINGS_DIR.glob("*.json"):
        files.append(file_path.name)
    
    return jsonify({"files": sorted(files)})


@app.route('/api/similar-indices/list')
def list_similar_indices():
    """List all available similar indices files."""
    if not SIMILAR_INDICES_DIR.exists():
        return jsonify({"error": "Similar indices directory not found"}), 404
    
    files = []
    for file_path in SIMILAR_INDICES_DIR.glob("*.json"):
        files.append(file_path.name)
    
    return jsonify({"files": sorted(files)})


@app.route('/api/embeddings')
def get_embeddings():
    """Serve the 2D embeddings JSON file."""
    filename = request.args.get('file', DEFAULT_EMBEDDINGS_FILE)
    
    # Security: ensure filename doesn't contain path traversal
    if '..' in filename or '/' in filename or '\\' in filename:
        return jsonify({"error": "Invalid filename"}), 400
    
    embeddings_file = EMBEDDINGS_DIR / filename
    
    if not embeddings_file.exists():
        return jsonify({"error": f"Embeddings file not found: {filename}"}), 404
    
    with open(embeddings_file, 'r') as f:
        data = json.load(f)
    
    return jsonify(data)


@app.route('/api/similar-indices')
def get_similar_indices():
    """Serve the similar indices JSON file."""
    filename = request.args.get('file', DEFAULT_SIMILAR_INDICES_FILE)
    
    # Security: ensure filename doesn't contain path traversal
    if '..' in filename or '/' in filename or '\\' in filename:
        return jsonify({"error": "Invalid filename"}), 400
    
    similar_indices_file = SIMILAR_INDICES_DIR / filename
    
    if not similar_indices_file.exists():
        return jsonify({"error": f"Similar indices file not found: {filename}"}), 404
    
    with open(similar_indices_file, 'r') as f:
        data = json.load(f)
    
    return jsonify(data)


@app.route('/api/bpm-key')
def get_bpm_key():
    """Serve the BPM and key JSON file."""
    if not BPM_KEY_FILE.exists():
        return jsonify({"error": "BPM/key file not found"}), 404
    
    with open(BPM_KEY_FILE, 'r') as f:
        data = json.load(f)
    
    return jsonify(data)


@app.route('/audio/<path:filename>')
def serve_audio(filename):
    """Serve audio files from the audio directory."""
    # Decode the filename in case it's URL encoded
    from urllib.parse import unquote
    filename = unquote(filename)
    
    if not AUDIO_DIR.exists():
        return jsonify({"error": "Audio directory not found"}), 404
    
    audio_file = AUDIO_DIR / filename
    
    if not audio_file.exists():
        return jsonify({"error": f"Audio file not found: {filename}"}), 404
    
    return send_from_directory(AUDIO_DIR, filename)


if __name__ == '__main__':
    print("Starting Music Explorer server...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)

