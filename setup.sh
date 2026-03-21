#!/bin/bash
set -e

echo "========================================="
echo "  RACE-FI Project Setup"
echo "========================================="

# 1. System dependencies
echo "[1/6] Installing system dependencies..."
sudo apt update -qq
sudo apt install -y build-essential libpq-dev python3.11 python3.11-venv python3.11-dev

# 2. Node.js — skip if already installed
echo "[2/6] Checking Node.js..."
if ! command -v node &> /dev/null; then
    curl -fsSL https://deb.nodesource.com/setup_lts.x | sudo -E bash -
    sudo apt install -y nodejs
else
    echo "Node already installed: $(node --version)"
fi

# 3. Docker — skip if already installed
echo "[3/6] Checking Docker..."
if ! command -v docker &> /dev/null; then
    sudo apt install -y ca-certificates gnupg
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
    https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
    sudo apt update
    sudo apt install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
    sudo usermod -aG docker $USER
else
    echo "Docker already installed: $(docker --version)"
fi

# 4. Python virtual environment
echo "[4/6] Setting up Python virtual environment..."
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip -q
pip install cython -q
pip install -r requirements.txt -q
echo "Python dependencies installed."

# 5. Frontend dependencies
echo "[5/6] Installing frontend dependencies..."
if [ -d "frontend" ]; then
    cd frontend
    npm install
    cd ..
else
    echo "frontend/ directory not found — skipping. Run npm install manually after Cursor generates the project."
fi

# 6. Environment file
echo "[6/6] Setting up environment file..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo ".env created from .env.example"
else
    echo ".env already exists — skipping."
fi

echo ""
echo "========================================="
echo "  Setup Complete!"
echo "========================================="
echo ""
echo "Versions installed:"
echo "  Python:  $(python3.11 --version)"
echo "  Node:    $(node --version)"
echo "  npm:     $(npm --version)"
echo "  Docker:  $(docker --version)"
echo "  psql:    $(psql --version)"
echo ""
echo "Next steps:"
echo "  1. Fill in credentials:          nano .env"
echo "  2. Add Kaggle token:             cp /path/to/kaggle.json ~/.kaggle/kaggle.json"
echo "  3. Start all services:           docker compose -f docker/docker-compose.yml up --build"
echo "  4. Activate venv each session:   source venv/bin/activate"
echo ""
