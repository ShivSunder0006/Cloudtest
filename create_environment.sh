#!/bin/bash

# Check if Anaconda is installed
if ! command -v conda &> /dev/null; then
    echo "Anaconda not found. Installing Anaconda..."
    
    # Download and install Anaconda (Linux x86_64)
    wget https://repo.anaconda.com/archive/Anaconda3-2023.09-0-Linux-x86_64.sh -O anaconda.sh
    bash anaconda.sh -b -p $HOME/anaconda3
    
    # Add conda to PATH
    export PATH="$HOME/anaconda3/bin:$PATH"
    echo 'export PATH="$HOME/anaconda3/bin:$PATH"' >> ~/.bashrc
    
    # Initialize conda
    conda init bash
    source ~/.bashrc
    
    # Clean up installer
    rm anaconda.sh
    
    echo "Anaconda installation completed!"
else
    echo "Anaconda is already installed."
fi

# Create conda environment
echo "Creating ml-project conda environment..."
conda create -n ml-project python=3.9 -y

# Activate environment
echo "Activating ml-project environment..."
source activate ml-project

# Install dependencies from dev_requirements.txt
echo "Installing dependencies..."
pip install -r dev_requirements.txt

# Install additional ML/DL libraries
pip install tensorflow torch torchvision gensim nltk streamlit fastapi uvicorn

# Install Jupyter kernel for this environment
echo "Setting up Jupyter kernel..."
python -m ipykernel install --user --name ml-project --display-name "Python (ml-project)"

echo "Environment setup completed!"
echo "To activate the environment, run: conda activate ml-project"
