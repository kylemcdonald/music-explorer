#!/bin/bash
# Script to run Essentia embedding processing with the correct virtual environment

cd "$(dirname "$0")"
source .venv-essentia/bin/activate
python process_essentia_embeddings.py


