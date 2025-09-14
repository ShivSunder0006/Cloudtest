#!/bin/bash

echo "🔧 Starting Development Environment..."

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ml-project

# Start API in background
echo "🚀 Starting API..."
python app/backend.py &
API_PID=$!

# Wait a moment
sleep 5

# Start Streamlit
echo "🌐 Starting Streamlit..."
streamlit run app/Home.py --server.port 8501

# Cleanup on exit
trap "kill $API_PID" EXIT
