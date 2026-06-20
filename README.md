# Gemma 4 Inference Optimizations

This repository contains a Jupyter Notebook demonstrating various techniques to optimize inference latency and memory footprint when running Google's **Gemma 4 (12B-it) Unified** model on a MacBook (Apple Silicon MPS / unified memory).

The primary goal is to profile, loosely benchmark, and compare the speed and memory trade-offs of several optimization methods.

---

## Repository Contents

*   **[Optimizing_Gemma4_Inference.ipynb](Optimizing_Gemma4_Inference.ipynb)**: The main benchmark notebook containing model setups, timed runs, memory tracking, and performance visualizations.

---

## Optimization Techniques Explored

### 1. Baseline Generation (No Cache)
The model generates text token-by-token. In this mode, Key-Value (KV) matrices are recomputed from scratch at every step, resulting in a quadratic computation cost ($O(N^2)$) relative to the sequence length.

### 2. KV-Caching
Instead of recomputing key and value states for previous tokens at every step, we store them in memory. The generation step only computes states for the newly added token, reducing execution complexity from $O(N^2)$ to $O(N)$ at the cost of additional memory.

### 3. torch.compile + Static Shape Inputs
Using PyTorch 2's JIT compilation (`torch.compile`), PyTorch analyzes the model graph and generates optimized kernel code (reducing Python interpreter overhead and fusing operations). Combining compilation with static shapes/dynamic shapes reduces runtime overhead on GPUs and Apple Silicon MPS.

### 4. PagedAttention
Inspired by virtual memory paging in operating systems, PagedAttention partitions the KV-Cache into non-contiguous physical memory blocks. This prevents memory fragmentation and allows dynamic sharing of cache pages across requests, significantly improving throughput for parallel generation. 

*Note: The native PagedAttention implementation inside PyTorch/Transformers has compatibility details with Gemma 4, which is highlighted in the notebook.*

### 5. Speculative Decoding
Speculative decoding uses a smaller, faster draft/assistant model (e.g. `google/gemma-4-12B-it-assistant`) to quickly generate a sequence of draft tokens. The larger target model (Gemma 4) then checks these draft tokens in a single parallel forward pass. Correct tokens are accepted, and incorrect ones are discarded and corrected, speeding up latency in situations where target model generation is memory-bandwidth bound.

### 6. Quantization (GGUF via Llama-CPP)
Quantization lowers the precision of model weights (e.g., from FP16/BF16 to 4-bit or 6-bit integer formats). GGUF is a robust file format designed for fast CPU/GPU loading and inference using `llama.cpp`. Quantization reduces the model memory footprint by 50-70% and increases memory bandwidth throughput, allowing larger models to run efficiently on unified memory MacBooks.

### 7. MLX-LM Serving
MLX is Apple's specialized array framework designed specifically for machine learning on Apple Silicon. `mlx-lm` provides native integration with Hugging Face models, fully utilizing Apple's Unified Memory Architecture (UMA) and Metal GPU accelerators to achieve state-of-the-art token generation speeds.

### 8. transformers-serve
A serving tool designed to expose Hugging Face models through an OpenAI-compatible web API. This abstraction allows offloading model generation to a background server process while querying it asynchronously with simple HTTP requests.

---

## How it is Profiled

Each technique's generation code is wrapped with a custom `PyTorchTimer` context manager:
*   Synchronizes hardware queues before starting and ending timers (critical for MPS/CUDA asynchronous execution).
*   Monitors peak memory consumption (using native CUDA APIs on GPUs and a background thread query on Apple Silicon).
*   Records values dynamically to visualize comparison charts at the end of the notebook.
