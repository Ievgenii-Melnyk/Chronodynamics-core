# Chronodynamics-core
Linear-scaling attention/memory core (256K context benchmarks) and zero-shot Qwen 2.5 architectural integration.
# Chronodynamics Core

Author: Ievgenii Melnyk  
Affiliation: Cherkasy State Technological University (ChDTU), Cherkasy, Ukraine  
Academic Profile: [Google Scholar](https://google.com) | Archive & Preprints: [Zenodo (Concept DOI: 10.5281/zenodo.23020821)](https://doi.org)

---

## Overview

Chronodynamics Core is an experimental linear-scaling attention and memory mechanism designed to process ultra-long continuous sequences without quadratic $O(N^2)$ memory bottlenecks. 

This repository contains the evolutionary codebase, reproducible PyTorch stress-test benchmarks up to 256K steps, and an architectural integration module tested on Qwen 2.5 (24 layers).

> Project Status: Phase 1 (Core Structural Hardening & Forward/Backward Verification) is completed. Benchmarks confirm numerical stability, linear-time inference on long contexts, and tensor compatibility with pre-trained Grouped-Query Attention (GQA) weights.

---

## Repository Structure

* chronodynamics_v5_reproduce.py — Reproducible core prototype (v5) demonstrating baseline linear state propagation.
* Хронодинаміка_V6.full.py — Full architecture implementation (v6) with expanded temporal field mechanics.
* run_benchmark_4000.py — Standard 4K-context baseline verification script.
* Chronodynamics_ultra_bencmarks.py — Standalone 256K ultra-context stress-test and point-anomaly localization benchmark.
* Без назви2.ipynb — Interactive Jupyter/Colab notebook with execution logs and Qwen 2.5 integration tests.

---

## Empirical Benchmarks (NVIDIA Tesla T4, 14.56 GiB VRAM)

### 1. Standalone Core Ultra-Context Stress Test (256K Steps)
Evaluated on a continuous 12-channel telemetry sequence (torch.Size([1, 256000, 12])) containing a localized point anomaly within the target window [185,000, 185,200]:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| Sequence Length | 256,000 steps | Linear scaling ($O(N)$) without OOM |
| Execution Latency | 1199.83 ms | ~213,360 tokens/sec throughput |
| Peak VRAM Usage | 9061.07 MB | Fits comfortably on a single 15 GB T4 GPU |
| Signal Localization | Step 185,125 | Exact detection within [185000, 185200] (<0.05% error) |

### 2. Zero-Shot Architectural Integration into Qwen 2.5 (24 Layers)
The standard attention layers across all 24 blocks of Qwen 2.5 (vocabulary size: 151,936) were replaced via runtime monkey-patching (chrono_root_g) with Rotary Position Embeddings (RoPE) disabled:

* GQA Tensor Bridge: Resolved asymmetric head counts (14 Query heads mapped to 2 Key/Value heads) using 7x dynamic tensor expansion (torch.repeat_interleave) without dimensional mismatch.
* Gradient & Numerical Stability: Implemented dual-clamping boundaries ([-50.0, 50.0] for operational attention logits and [-0.05, 0.05] post-backward gradient clamping) alongside an adaptive torch.nan_to_num buffer.
* Training Convergence: Verified real backpropagation weight updates on the 151,936-token vocabulary, achieving continuous loss reduction from **5.6484 to 5.5000**.
* Hardware Footprint & Boundaries: 20.20 ms per 1,000 tokens; stable full-backprop execution ceiling at **8,000 tokens** (triggers hardware OutOfMemoryError at 16,000 tokens on 14.56 GiB VRAM).
* Generation Coherence: Maintained morphological and syntactic coherence in autoregressive generation (temperature=0.8) even with legacy RoPE encodings stripped.

---

## Reproduction Protocol

To reproduce the benchmarks cleanly and avoid PyTorch CUDA allocator fragmentation on consumer/Colab GPUs (e.g., Tesla T4):

1. Initialize Hardware State: Clear active VRAM cache (torch.cuda.empty_cache()) or restart the runtime session before testing boundary limits.
2. Run Standalone Verification: Execute Chronodynamics_ultra_bencmarks.py to verify raw tensor latency and 256K localization metrics.
3. Apply Qwen 2.5 Injection: Run the Qwen 2.5 integration script once per clean session to patch all 24 transformer layers (avoid double-patching within the same runtime).
4. Run Optimization Loop: Execute the backpropagation test block within the same session while the dual-clamping buffers are active.

---

## Citation

If you reference this architecture or benchmark suite in your research, please cite:

@software{melnyk2026chronodynamics,
  author       = {Melnyk, Ievgenii},
  title        = {Chronodynamics Core: Linear-Scaling Attention Architecture and Qwen 2.5 Integration},
  year         = {2026},
  publisher    = {Zenodo / GitHub},
  institution  = {Cherkasy State Technological University},
  doi          = {10.5281/zenodo.23020821},
  url          = {https://github.com}
}
## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
