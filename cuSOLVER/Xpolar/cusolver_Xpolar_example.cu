/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "cusolver_utils.h"

int main() {
    cusolverDnHandle_t cusolverH = NULL;
    cudaStream_t stream = NULL;
    cusolverDnParams_t params = NULL;

    using data_type = double;

    const int64_t m = 4;
    const int64_t n = 3;
    const int64_t lda = m;
    const int64_t ldh = n;

    /*
     *       | 1 2  3 |
     *   A = | 4 5  6 |
     *       | 7 8 10 |
     *       | 1 0  1 |
     */
    const std::vector<data_type> A = {1.0, 4.0, 7.0, 1.0, 2.0, 5.0, 8.0, 0.0, 3.0, 6.0, 10.0, 1.0};
    std::vector<data_type> Up(lda * n, 0); /* m-by-n factor with orthonormal columns */
    std::vector<data_type> H(ldh * n, 0);  /* n-by-n symmetric positive semidefinite factor */

    /* A negative value on entry selects the default algorithm; a positive
     * value would be added to the diagonal as a perturbation. */
    double res_nrm = -1.0;
    double A_nrmF = 0;
    double rcond = 0;
    int info = 0;

    data_type *d_A = nullptr;    /* device copy of A, overwritten by Up */
    data_type *d_H = nullptr;    /* device H */
    double *d_res_nrm = nullptr; /* in: perturbation request, out: applied perturbation */
    double *d_A_nrmF = nullptr;  /* |A|_F */
    double *d_rcond = nullptr;   /* reciprocal condition number estimate of A */
    int *d_info = nullptr;       /* error info */

    size_t workspaceInBytesOnDevice = 0; /* size of device workspace */
    void *d_work = nullptr;              /* device workspace */
    size_t workspaceInBytesOnHost = 0;   /* size of host workspace */
    void *h_work = nullptr;              /* host workspace */

    std::printf("A = (matlab base-1)\n");
    print_matrix(static_cast<int>(m), static_cast<int>(n), A.data(), static_cast<int>(lda));
    std::printf("=====\n");

    /* step 1: create cusolver handle, bind a stream */
    CUSOLVER_CHECK(cusolverDnCreate(&cusolverH));

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUSOLVER_CHECK(cusolverDnSetStream(cusolverH, stream));
    CUSOLVER_CHECK(cusolverDnCreateParams(&params));

    /* step 2: copy A and the perturbation request to the device */
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(data_type) * A.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_H), sizeof(data_type) * H.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_res_nrm), sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A_nrmF), sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_rcond), sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_info), sizeof(int)));

    CUDA_CHECK(cudaMemcpyAsync(d_A, A.data(), sizeof(data_type) * A.size(), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_res_nrm, &res_nrm, sizeof(double), cudaMemcpyHostToDevice, stream));

    /* step 3: query working space of the polar decomposition */
    CUSOLVER_CHECK(cusolverDnXpolar_bufferSize(
        cusolverH, params, CUBLAS_FILL_MODE_FULL, m, n, traits<data_type>::cuda_data_type, d_A,
        lda, traits<data_type>::cuda_data_type, d_H, ldh, traits<data_type>::cuda_data_type,
        &workspaceInBytesOnDevice, &workspaceInBytesOnHost));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_work), workspaceInBytesOnDevice));

    if (workspaceInBytesOnHost > 0) {
        h_work = reinterpret_cast<void *>(malloc(workspaceInBytesOnHost));
        if (h_work == nullptr) {
            throw std::runtime_error("Error: h_work not allocated.");
        }
    }

    /* step 4: polar decomposition A = Up * H; Up overwrites A */
    CUSOLVER_CHECK(cusolverDnXpolar(
        cusolverH, params, CUBLAS_FILL_MODE_FULL, m, n, traits<data_type>::cuda_data_type, d_A,
        lda, traits<data_type>::cuda_data_type, d_H, ldh, traits<data_type>::cuda_data_type,
        d_work, workspaceInBytesOnDevice, h_work, workspaceInBytesOnHost, d_res_nrm, d_A_nrmF,
        d_rcond, d_info));

    CUDA_CHECK(cudaMemcpyAsync(Up.data(), d_A, sizeof(data_type) * Up.size(),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(H.data(), d_H, sizeof(data_type) * H.size(),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(&res_nrm, d_res_nrm, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&A_nrmF, d_A_nrmF, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&rcond, d_rcond, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::printf("after Xpolar: info = %d\n", info);
    bool passed = (info == 0);
    if (info < 0) {
        std::printf("%d-th parameter is wrong \n", -info);
    } else if (info > 0) {
        std::printf("WARNING: info = %d : Xpolar did not converge \n", info);
    }
    std::printf("=====\n");

    /* the factors are printed and checked only after a successful call */
    if (passed) {
        std::printf("Up = (matlab base-1)\n");
        print_matrix(static_cast<int>(m), static_cast<int>(n), Up.data(), static_cast<int>(lda));
        std::printf("=====\n");

        std::printf("H = (matlab base-1)\n");
        print_matrix(static_cast<int>(n), static_cast<int>(n), H.data(), static_cast<int>(ldh));
        std::printf("=====\n");

        std::printf("applied perturbation = %E\n", res_nrm);
        std::printf("|A|_F = %E\n", A_nrmF);
        std::printf("reciprocal condition number estimate = %.2E\n", rcond);
        std::printf("=====\n");

        /* step 5: check |A - Up*H|_F / |A|_F, |Up**T*Up - I|_F and |H - H**T|_F / |H|_F */
        double nrm_res = 0;
        double nrm_A = 0;
        for (int64_t j = 0; j < n; j++) {
            for (int64_t i = 0; i < m; i++) {
                double uph = 0;
                for (int64_t l = 0; l < n; l++) {
                    uph += Up[i + lda * l] * H[l + ldh * j];
                }
                const double diff = A[i + lda * j] - uph;
                nrm_res += diff * diff;
                nrm_A += A[i + lda * j] * A[i + lda * j];
            }
        }

        double nrm_orth = 0;
        double nrm_sym = 0;
        double nrm_H = 0;
        for (int64_t j = 0; j < n; j++) {
            for (int64_t l = 0; l < n; l++) {
                double utu = 0;
                for (int64_t i = 0; i < m; i++) {
                    utu += Up[i + lda * j] * Up[i + lda * l];
                }
                const double diff_orth = utu - ((j == l) ? 1.0 : 0.0);
                const double diff_sym = H[j + ldh * l] - H[l + ldh * j];
                nrm_orth += diff_orth * diff_orth;
                nrm_sym += diff_sym * diff_sym;
                nrm_H += H[j + ldh * l] * H[j + ldh * l];
            }
        }

        const double residual = std::sqrt(nrm_res / nrm_A);
        const double orthogonality = std::sqrt(nrm_orth);
        const double symmetry = std::sqrt(nrm_sym / nrm_H);
        std::printf("|A - Up*H|_F / |A|_F = %E\n", residual);
        std::printf("|Up**T*Up - I|_F = %E\n", orthogonality);
        std::printf("|H - H**T|_F / |H|_F = %E\n", symmetry);
        std::printf("=====\n");

        for (const double value : {residual, orthogonality, symmetry}) {
            if (!std::isfinite(value)) {
                passed = false;
            }
        }
    }
    std::printf("Check: %s\n", passed ? "PASSED" : "FAILED");

    /* free resources */
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_H));
    CUDA_CHECK(cudaFree(d_res_nrm));
    CUDA_CHECK(cudaFree(d_A_nrmF));
    CUDA_CHECK(cudaFree(d_rcond));
    CUDA_CHECK(cudaFree(d_info));
    CUDA_CHECK(cudaFree(d_work));
    free(h_work);

    CUSOLVER_CHECK(cusolverDnDestroyParams(params));
    CUSOLVER_CHECK(cusolverDnDestroy(cusolverH));

    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaDeviceReset());

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
