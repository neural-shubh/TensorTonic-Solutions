
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void online_softmax_kernel(
    const void* input,
    void* output,
    int rows,
    int cols,
    long long input_row_stride,
    long long input_col_stride,
    long long output_row_stride,
    long long output_col_stride,
    int dtype_code
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) return;

    extern __shared__ float shared[];

    float* shared_max = shared;
    float* shared_sum = shared + blockDim.x;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Step 1: Local online softmax summary
    for (int col = tid; col < cols; col += blockDim.x) {

        long long idx =
            (long long)row * input_row_stride +
            (long long)col * input_col_stride;

        float x;

        if (dtype_code == 0) {
            x = ((const float*)input)[idx];
        }
        else if (dtype_code == 1) {
            x = __half2float(((const __half*)input)[idx]);
        }
        else {
            x = __bfloat162float(
                ((const __nv_bfloat16*)input)[idx]
            );
        }

        float new_max = fmaxf(local_max, x);

        local_sum =
            expf(local_max - new_max) * local_sum +
            expf(x - new_max);

        local_max = new_max;
    }

    // Step 2: Store local summaries
    shared_max[tid] = local_max;
    shared_sum[tid] = local_sum;

    __syncthreads();

    // Step 3: Parallel reduction
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {

        if (tid < stride) {

            float m1 = shared_max[tid];
            float l1 = shared_sum[tid];

            float m2 = shared_max[tid + stride];
            float l2 = shared_sum[tid + stride];

            if (l1 == 0.0f) {
                shared_max[tid] = m2;
                shared_sum[tid] = l2;
            }
            else if (l2 == 0.0f) {
                // Keep first summary unchanged.
            }
            else {
                float new_max = fmaxf(m1, m2);

                float new_sum =
                    expf(m1 - new_max) * l1 +
                    expf(m2 - new_max) * l2;

                shared_max[tid] = new_max;
                shared_sum[tid] = new_sum;
            }
        }

        __syncthreads();
    }

    // Step 4: Get final row summary
    float row_max = shared_max[0];
    float row_sum = shared_sum[0];

    // Step 5: Write normalized output
    for (int col = tid; col < cols; col += blockDim.x) {

        long long input_idx =
            (long long)row * input_row_stride +
            (long long)col * input_col_stride;

        long long output_idx =
            (long long)row * output_row_stride +
            (long long)col * output_col_stride;

        float x;

        if (dtype_code == 0) {
            x = ((const float*)input)[input_idx];
        }
        else if (dtype_code == 1) {
            x = __half2float(((const __half*)input)[input_idx]);
        }
        else {
            x = __bfloat162float(
                ((const __nv_bfloat16*)input)[input_idx]
            );
        }

        float probability = expf(x - row_max) / row_sum;

        if (dtype_code == 0) {
            ((float*)output)[output_idx] = probability;
        }
        else if (dtype_code == 1) {
            ((__half*)output)[output_idx] =
                __float2half(probability);
        }
        else {
            ((__nv_bfloat16*)output)[output_idx] =
                __float2bfloat16(probability);
        }
    }
}

extern "C" void solve(
    const void* input,
    void* output,
    int rows,
    int cols,
    long long input_row_stride,
    long long input_col_stride,
    long long output_row_stride,
    long long output_col_stride,
    int block_size,
    int dtype_code
) {
    if (
        rows < 0 ||
        cols < 0 ||
        block_size < 32 ||
        block_size > 1024 ||
        (block_size & (block_size - 1)) != 0 ||
        dtype_code < 0 ||
        dtype_code > 2
    ) {
        cudaDeviceSynchronize();
        return;
    }

    if (rows == 0 || cols == 0) {
        cudaDeviceSynchronize();
        return;
    }

    size_t shared_bytes =
        2 * block_size * sizeof(float);

    online_softmax_kernel<<<rows, block_size, shared_bytes>>>(
        input,
        output,
        rows,
        cols,
        input_row_stride,
        input_col_stride,
        output_row_stride,
        output_col_stride,
        dtype_code
    );

    cudaDeviceSynchronize();
}
