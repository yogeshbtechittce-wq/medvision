import os
import sys
import spaces
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Satisfy Hugging Face ZeroGPU startup validator
@spaces.GPU
def init_gpu_scheduler():
    return torch.cuda.is_available()

init_gpu_scheduler()

from app.main import app

if __name__ == "__main__":
    import uvicorn
    # Use environment port (default to 7860) for the FastAPI server
    port = int(os.environ.get("PORT", 7860))
    print(f"Starting uvicorn on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
