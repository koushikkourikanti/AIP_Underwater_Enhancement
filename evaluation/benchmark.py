import time
import importlib
import numpy as np

try:
    torch = importlib.import_module("torch")
except ImportError:
    torch = None


def measure_inference_time(model, input_tensor, num_warmup=10, num_runs=50, device="cuda"):
    """Benchmarks the average forward pass runtime of a model with proper GPU synchronization.

    Args:
        model (torch.nn.Module): The neural network model to benchmark.
        input_tensor (torch.Tensor): A sample input tensor matching model input dimensions.
        num_warmup (int): Number of unrecorded warmup iterations to stabilize CUDA clocks.
        num_runs (int): Number of timed iterations to average over.
        device (str): Device to run inference on ('cuda' or 'cpu').

    Returns:
        dict: A dictionary containing average, minimum, and maximum runtime in milliseconds.
    """
    if torch is None:
        raise ImportError("PyTorch is required for inference benchmarking. Install it with 'pip install torch'.")

    model.eval()
    input_tensor = input_tensor.to(device)
    model = model.to(device)

    is_cuda = (device == "cuda" and torch.cuda.is_available())

    # 1. Warmup iterations (crucial for stabilizing GPU caches and clock speeds)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)
            if is_cuda:
                torch.cuda.synchronize()

    # 2. Timed benchmarking runs
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if is_cuda:
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            
            _ = model(input_tensor)
            
            if is_cuda:
                torch.cuda.synchronize()
                
            end_time = time.perf_counter()
            
            # Convert seconds to milliseconds
            latencies.append((end_time - start_time) * 1000.0)

    return {
        "avg_latency_ms": float(np.mean(latencies)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "fps": float(1000.0 / np.mean(latencies))
    }


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("PyTorch is required for the benchmark test. Install it with 'pip install torch'.")

    # Quick sanity test using a dummy PyTorch model and tensor
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv(x)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running benchmark test on device: {device}")
    
    net = DummyModel()
    dummy_input = torch.randn(1, 3, 256, 256)
    
    results = measure_inference_time(net, dummy_input, num_warmup=5, num_runs=20, device=device)
    print("Benchmark Results:")
    print(f"  Average Latency: {results['avg_latency_ms']:.2f} ms")
    print(f"  Throughput (FPS): {results['fps']:.2f}")