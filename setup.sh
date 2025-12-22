#!/bin/bash
# Setup script for weather classification project

echo "Setting up weather classification project..."

# Create virtual environment (if not exists)
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt

# Create data split
echo "Creating data split..."
python3 -m src.data_utils

echo "Setup complete!"
echo "To activate the environment, run: source venv/bin/activate"

