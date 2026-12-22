#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    // Shared memory for input tiles
    __shared__ float tile_A[TILE_DIM][TILE_DIM];
    __shared__ float tile_B[TILE_DIM][TILE_DIM];

    // Thread coordinates inside the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Global output coordinates
    int row = blockIdx.y * TILE_DIM + ty;
    int col = blockIdx.x * TILE_DIM + tx;

    float sum = 0.0f;

    // Number of tiles required along K
    int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;

    for (int t = 0; t < num_tiles; t++) {

        // Load A tile
        int a_col = t * TILE_DIM + tx;

        if (row < M && a_col < K)
            tile_A[ty][tx] = A[row * K + a_col];
        else
            tile_A[ty][tx] = 0.0f;

        // Load B tile
        int b_row = t * TILE_DIM + ty;

        if (b_row < K && col < N)
            tile_B[ty][tx] = B[b_row * N + col];
        else
            tile_B[ty][tx] = 0.0f;

        // Wait until all threads finish loading
        __syncthreads();

        // Multiply the tiles
        for (int i = 0; i < TILE_DIM; i++) {
            sum += tile_A[ty][i] * tile_B[i][tx];
        }

        // Wait before reusing shared memory
        __syncthreads();
    }

    // Store result
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

extern "C" void solve(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    dim3 threads(TILE_DIM, TILE_DIM);

    dim3 blocks(
        (N + TILE_DIM - 1) / TILE_DIM,
        (M + TILE_DIM - 1) / TILE_DIM
    );

    tiled_matmul_kernel<<<blocks, threads>>>(
        A, B, C, M, N, K
    );

    cudaDeviceSynchronize();
}
