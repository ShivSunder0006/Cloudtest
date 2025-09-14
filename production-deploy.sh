#!/bin/bash

echo "🏭 Production Deployment - CNN Sentiment Analysis"
echo "=" * 60

# Activate environment
conda activate ml-project

# Kill existing processes
pkill -f "uvicorn" 2>/dev/null
pkill -f "streamlit" 2>/dev/null
sleep 2

echo "🚀 Starting API Backend (Production Mode)..."
# Start API with production settings
uvicorn app.backend:app --host 0.0.0.0 --port 8000 --workers 1 --access-log &
API_PID=$!

# Wait for API
sleep 10

# Test API
if curl -f http://localhost:8000/health >/dev/null 2>&1; then
    echo "✅ API Backend: RUNNING"
else
    echo "❌ API Backend: FAILED"
    exit 1
fi

echo "🌐 Starting Web Interface..."
# Start Streamlit
streamlit run app/Home.py --server.port 8501 --server.address 0.0.0.0 --server.headless true &
STREAMLIT_PID=$!

# Wait for Streamlit
sleep 15

echo ""
echo "🎉 PRODUCTION DEPLOYMENT COMPLETE!"
echo "=" * 60
echo "🌐 Web Interface: http://localhost:8501"
echo "📊 API Backend: http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
echo "💚 Health Check: http://localhost:8000/health"
echo ""

# Test complete system
echo "🧪 System Test:"
curl -s -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this amazing product!"}' | \
  python -c "import sys, json; data=json.load(sys.stdin); print(f'✅ Prediction: {data[\"predicted_sentiment\"]} (confidence: {data[\"confidence\"]:.3f})')"

echo ""
echo "🎭 Your CNN Sentiment Analysis Application is LIVE!"
echo "🛑 To stop: Press Ctrl+C or run 'pkill -f \"uvicorn|streamlit\"'"
echo ""

# Keep running
trap "kill $API_PID $STREAMLIT_PID; echo 'Services stopped.'" EXIT
wait $API_PID $STREAMLIT_PID
