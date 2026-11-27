# Setup Guide

## Environment Setup

### 1. System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.11 | 3.11+ |
| RAM | 16 GB | 64 GB |
| Disk | 10 GB free | 20 GB free |
| GPU | None (CPU works) | NVIDIA with 8+ GB VRAM |
| OS | Windows 10/11, Ubuntu 22.04+ | Windows 11 |

### 2. Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

### 3. Install Dependencies

```bash
# CPU-only install
pip install -r requirements.txt

# GPU-accelerated (recommended if you have NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install faiss-gpu-cu12
pip install -r requirements.txt
```

### 4. Verify GPU

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### 5. Ollama Setup

```bash
# Install Ollama from https://ollama.com/
# Start the server
ollama serve

# Pull the model (in another terminal)
ollama pull llama3.1:8b

# Verify
curl http://localhost:11434/v1/models
```

### 6. Environment Configuration

```bash
# Copy the example config
copy .env.example .env

# Edit .env with your settings
# Key settings:
#   RAG_USE_GPU=true
#   RAG_SHESHNAG_API_KEY=gk-your-key (if using Sheshnag)
```

### 7. Download Dataset

```bash
python scripts/prepare_dataset.py
```

Expected output:
```
  DATASET STATISTICS
============================================================
  Documents:          5,183
  Queries:            300
  Relevance pairs:    339
  Queries with rels:  300
============================================================
```

### 8. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

### 9. Verify Installation

```bash
# Quick sanity check
python -c "
from src.config import SystemConfig, ExperimentConfig
from src.utils.hardware import log_hardware_summary, get_hardware_info
from src.utils.logging_config import setup_logging
setup_logging()
log_hardware_summary()
info = get_hardware_info()
print(f'GPU: {info[\"gpu\"][\"cuda_available\"]}')
print('All systems operational.')
"
```

## Sheshnag Setup (Optional)

1. Navigate to https://sheshnag.dau.ac.in
2. Log in with your university credentials
3. Go to **Dashboard → API Keys**
4. Generate a Personal API Key
5. Add it to your `.env` file:
   ```
   RAG_SHESHNAG_API_KEY=gk-your-generated-key
   ```

Sheshnag is used **only** for batch LLM answer generation and evaluation.
All embedding, indexing, and retrieval experiments run locally.

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from project root, or add project root to `PYTHONPATH` |
| CUDA out of memory | Reduce `batch_size` in embedding config, or use `device: cpu` |
| Ollama connection refused | Ensure `ollama serve` is running in another terminal |
| FAISS import error | Ensure only one of `faiss-cpu` or `faiss-gpu-cu12` is installed |
| Sheshnag 401 error | Check your API key in `.env` |
