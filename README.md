# CodeAnthology

I'm learning CUDA with the goal of becoming a GPU engineer. This is a collection of small Python programs that I'll run, modify, and build on as I learn.

The first 20 examples were prepared with AI assistance. A bot publishes one per day from the visible queue. Most use CuPy; vector addition and Mandelbrot include custom CUDA kernels. GPU execution hasn't been verified yet.

## Run an example

Use Python 3.11-3.12 and an NVIDIA GPU. With a compatible CUDA 12.x environment:

```text
python -m pip install -r requirements-cuda12.txt
python queue/001_gpu_matrix_multiplication/main.py
```

Each program checks its result against NumPy. See [CuPy installation](https://docs.cupy.dev/en/stable/install.html) for other CUDA versions or compilation requirements.

## Daily publishing

Push this folder's contents, including `.github/`, to the default branch of a repository named CodeAnthology. Enable Actions with permission to write contents.

The bot publishes at 17:23 UTC daily, starting December 8, 2026, and stops making changes after 20 releases. Repeat runs on the same Pacific date do nothing. Missed days aren't backdated. GitHub schedules can be delayed.

Publishing uses no AI tokens. Commits are attributed to the bot, so they aren't personal coding contributions.

## Published programs

<!-- INDEX_START -->
- 2026-12-08 - [001 gpu matrix multiplication](programs/001_gpu_matrix_multiplication/README.md)
<!-- INDEX_END -->

## Learning roadmap

| Days | Topics | Practice |
| --- | --- | --- |
| 1-4 | Matrix multiplication, vector addition, SAXPY, transpose | Threads, blocks, indexing, device memory |
| 5-8 | Reduction, dot product, prefix sum, histogram | Aggregation and parallel dependencies |
| 9-12 | ReLU, softmax, normalization, distances | Numerical stability and temporary allocations |
| 13-16 | Monte Carlo, blur, derivatives, heat diffusion | Sampling, stencils, boundary conditions |
| 17-20 | N-body acceleration, FFT filtering, sorting, Mandelbrot | Combine techniques and choose an example to optimize |

For each example: run it, explain the result, change something, and record what I learned. After day 20, compare a custom kernel with CuPy using warmup and GPU timing.

Publisher checks: `node --test tests/publish.test.mjs` (Node.js 22+). The workflow checks Python syntax; GPU validation runs locally.
