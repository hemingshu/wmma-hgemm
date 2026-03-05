#include "tester.h"

#define GEMM_FUNC(name) void name(half *A, half *B, half *C, size_t M, size_t N, size_t K)

GEMM_FUNC(naive_gemm);
GEMM_FUNC(cublasTensorOp);
GEMM_FUNC(wmmaNaive);
GEMM_FUNC(wmmaSharemem);
GEMM_FUNC(wmmaDoublebuf);
GEMM_FUNC(wmma32m8n16k);
GEMM_FUNC(wmmaStage);
GEMM_FUNC(wmmaL2cache);
GEMM_FUNC(wmmaSharememC);


int main() {
    size_t test_poistions[] = {512, 1024, 2048, 4096,8192,16384, 32768};
    //size_t test_poistions[] = {4096};
    for (size_t pos : test_poistions) {
        HLOG("Testing position: %zu", pos);
        Tester tester(pos, pos, pos, 1, 10, 100, true);
        tester.evaluate(cublasTensorOp, "cublas-tensor-op");
        tester.evaluate(naive_gemm, "native-gemm");
        tester.evaluate(wmmaNaive, "wmma-naive");
        tester.evaluate(wmmaSharemem, "wmma-sharemem");
        tester.evaluate(wmmaDoublebuf, "wmma-doublebuf");
        //tester.evaluate(wmma32m8n16k, "wmma-32m8n16k");
        tester.evaluate(wmmaStage, "wmma-stage");
        tester.evaluate(wmmaL2cache, "wmma-L2cache");
        tester.evaluate(wmmaSharememC, "wmma-sharememC");
    }   

    HLOG("Done");
    return 0;
}