#!/bin/bash

echo "🚀 Starting CNN Sentiment Analysis Deployment..."

# Stop existing containers
echo "🛑 Stopping existing containers..."
docker-compose down

# Build and start services
echo "🔨 Building and starting services..."
docker-compose up --build -d

# Wait for services to be healthy
echo "⏳ Waiting for services to be healthy..."
sleep 30

# Check health
echo "🔍 Checking service health..."
curl -f http://localhost:8000/health && echo "✅ API is healthy"
curl -f http://localhost:8501/_stcore/health && echo "✅ Streamlit is healthy"

echo "🎉 Deployment complete!"
echo "📊 API Documentation: http://localhost:8000/docs"
echo "🌐 Web Interface: http://localhost:8501"
