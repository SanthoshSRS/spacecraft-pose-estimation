#!/bin/bash

echo "Installing dependencies for Classical Canny + PnP Pose Estimation..."
echo

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8+ from https://www.python.org/"
    exit 1
fi

echo "Python found. Installing packages..."
echo

# Install requirements
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo
    echo "==================================="
    echo "Installation complete!"
    echo "==================================="
    echo
    echo "Quick start:"
    echo "  cd src"
    echo "  python main.py --build_database"
    echo "  python main.py --evaluate --n_test_images 50"
    echo
    echo "For more details, see QUICKSTART.md"
    echo
else
    echo
    echo "ERROR: Installation failed"
    echo "Please check the error messages above"
    echo
    exit 1
fi
