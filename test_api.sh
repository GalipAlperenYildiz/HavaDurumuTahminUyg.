#!/bin/bash
# Test script for Weather Classification API

API_URL="http://localhost:8000"

echo "=== Weather Classification API Test ==="
echo ""

# Test 1: Health check
echo "1. Testing health endpoint..."
curl -s "$API_URL/health" | python3 -m json.tool
echo ""

# Test 2: Model info
echo "2. Testing info endpoint..."
curl -s "$API_URL/info" | python3 -m json.tool
echo ""

# Test 3: Root endpoint
echo "3. Testing root endpoint..."
curl -s "$API_URL/" | python3 -m json.tool
echo ""

# Test 4: Prediction (if image file provided)
if [ -f "$1" ]; then
    echo "4. Testing prediction with image: $1"
    curl -s -X POST "$API_URL/predict" \
         -H "accept: application/json" \
         -H "Content-Type: multipart/form-data" \
         -F "file=@$1" | python3 -m json.tool
else
    echo "4. Skipping prediction test (no image file provided)"
    echo "   Usage: ./test_api.sh path/to/image.jpg"
fi

echo ""
echo "=== Test Complete ==="

