#!/bin/bash
# Build script for Weather Classification

set -e

echo "🔨 Building Weather Classification Package"
echo "=========================================="
echo ""

# Clean previous builds
echo "🧹 Cleaning previous builds..."
rm -rf build/ dist/ *.egg-info/
echo "✅ Cleaned"

# Build package
echo ""
echo "📦 Building package..."
python3 setup.py sdist bdist_wheel
echo "✅ Package built"

# Show results
echo ""
echo "📊 Build Results:"
ls -lh dist/

echo ""
echo "✅ Build complete!"
echo ""
echo "📦 Install with:"
echo "   pip install dist/weather-classification-1.0.0.tar.gz"
echo ""
echo "🐳 Or use Docker:"
echo "   docker build -t weather-classification ."
echo "   docker-compose up"

