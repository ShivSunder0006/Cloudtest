#!/bin/bash

echo "🏭 Starting Production Environment with Docker..."

# Build and start with docker-compose
docker-compose up --build

echo "🎉 Production environment started!"
