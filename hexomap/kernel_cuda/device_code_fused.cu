/*
 * HEXOMAP fused simulation + hit-ratio kernel (APS nf-HEDM geometry).
 *
 * This file is NOT compiled on its own. fast_recon.py compiles it appended to
 * the unmodified kernel_cuda/device_code.cu, so the physics device functions
 * GetScatteringOmegas() and GetPeak() used here are exactly the original code.
 *
 * What changes relative to simulation() + hitratio_multi_detector():
 *   - Both steps run in one kernel. The per-peak intermediate arrays
 *     (aiJ, aiK, afOmega, abHit, aiRotN: NOri*NG*2*NDet entries each) are never
 *     written to or read back from GPU global memory.
 *   - One warp (32 threads) handles one (voxel, orientation) pair; lanes stride
 *     over the reciprocal lattice vectors G and the counts are summed with
 *     warp shuffles. Integer counts, so the sum order does not matter.
 *   - 1D grid over NVoxel*NOrientation, so the 65535 gridDim.y limit of the
 *     original simulation() launch no longer caps the orientation batch size.
 *
 * What does NOT change:
 *   - Scattering vector, omega solutions, eta/chi limits, detector intersection
 *     and pixel flooring: same device functions, same arithmetic order.
 *   - The rotation-frame index uses detector 0's omega range for every detector,
 *     exactly as the original simulation() kernel does.
 *   - A simulated peak counts toward iPeakCnt only if it lands on all detectors,
 *     and counts as a hit only if the experimental pixel is lit on all detectors.
 *     Out-of-range lookups count as "not lit" (same as the bounds-checked v0.4 code).
 *   - afHitRatio = hits / peakCount (0 when peakCount == 0).
 */

// MODE 0: experimental data is one byte per pixel (the existing acExpDataD layout)
// MODE 1: experimental data is bit-packed, 1 bit per pixel, little bit order
//         (same flat pixel index as MODE 0: byte = idx >> 3, bit = idx & 7)
template <int MODE>
__device__ __forceinline__ unsigned int hex_exp_pixel(const unsigned char* __restrict__ acExpData, size_t lOffset)
{
    if (MODE == 0) {
        return (unsigned int)__ldg(acExpData + lOffset);
    } else {
        return ((unsigned int)__ldg(acExpData + (lOffset >> 3)) >> (unsigned int)(lOffset & 7)) & 1u;
    }
}

template <int MODE>
__device__ __forceinline__ void hex_fused_body(
        const int iNVoxel, const int iNOrientation, const int iNG, const int iNDet, const int iNRot,
        const float* __restrict__ afOrientation, const float* __restrict__ afVoxelPos,
        const float fBeamEnergy, const float fEtaLimit,
        const float* __restrict__ afDetInfo, const float* __restrict__ afG,
        const unsigned char* __restrict__ acExpData, const int iExpNK, const int iExpNJ,
        float* afHitRatio, int* aiPeakCnt)
{
    const int iLane = threadIdx.x & 31;
    const int iWarp = threadIdx.x >> 5;
    const long long lOri = (long long)blockIdx.x * (long long)(blockDim.x >> 5) + iWarp;
    const long long lNTotal = (long long)iNVoxel * (long long)iNOrientation;
    if (lOri >= lNTotal) {
        return;  // warp-uniform exit: every lane of this warp has the same lOri
    }
    const int iVoxel = (int)(lOri / iNOrientation);
    const float* afMat = afOrientation + lOri * 9;
    const float* afPos = afVoxelPos + (long long)iVoxel * 3;
    const int nSlice = iNDet * iNRot;

    int iPeakCnt = 0;
    int iHitCnt = 0;

    for (int g = iLane; g < iNG; g += 32) {
        // --- identical to simulation(): G rotated into the lab frame ---
        float afScatteringVec[3] = {0, 0, 0};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                afScatteringVec[i] += afMat[i * 3 + j] * afG[g * 3 + j];
            }
        }
        float fOmegaRes1, fOmegaRes2, fTwoTheta, fEta, fChi;
        if (!GetScatteringOmegas(fOmegaRes1, fOmegaRes2, fTwoTheta, fEta, fChi, afScatteringVec, fBeamEnergy)) {
            continue;  // no diffraction for this G: original leaves abHit = false for all slots
        }
        // rotation-frame index, original formula (detector 0's omega range, see header)
        int iRotN1 = floor((fOmegaRes1 - afDetInfo[17]) / (afDetInfo[18] - afDetInfo[17]) * (afDetInfo[16] - 1));
        int iRotN2 = floor((fOmegaRes2 - afDetInfo[17]) / (afDetInfo[18] - afDetInfo[17]) * (afDetInfo[16] - 1));

        // Per detector: does each omega solution land on it, and is that pixel lit?
        // A lookup is only done while all earlier detectors were hit and lit, so the
        // result equals the original "allTrue0, then allTrue1" logic.
        bool bAll1 = true, bLit1 = true;   // omega solution 1
        bool bAll2 = true, bLit2 = true;   // omega solution 2
        for (int d = 0; d < iNDet; d++) {
            int iJ1 = 0, iJ2 = 0, iK1 = 0, iK2 = 0;
            bool bHit1 = false, bHit2 = false;
            GetPeak(iJ1, iJ2, iK1, iK2, bHit1, bHit2,
                    fOmegaRes1, fOmegaRes2, fTwoTheta, fEta, fChi, fEtaLimit,
                    afPos, afDetInfo + 19 * d);
            bAll1 = bAll1 && bHit1;
            bAll2 = bAll2 && bHit2;
            if (bAll1 && bLit1) {
                int iz = d * iNRot + iRotN1;
                if (iz < 0 || iz >= nSlice || iK1 < 0 || iK1 >= iExpNK || iJ1 < 0 || iJ1 >= iExpNJ) {
                    bLit1 = false;
                } else {
                    size_t lOffset = ((size_t)iz * iExpNK + iK1) * (size_t)iExpNJ + iJ1;
                    bLit1 = hex_exp_pixel<MODE>(acExpData, lOffset) != 0u;
                }
            }
            if (bAll2 && bLit2) {
                int iz = d * iNRot + iRotN2;
                if (iz < 0 || iz >= nSlice || iK2 < 0 || iK2 >= iExpNK || iJ2 < 0 || iJ2 >= iExpNJ) {
                    bLit2 = false;
                } else {
                    size_t lOffset = ((size_t)iz * iExpNK + iK2) * (size_t)iExpNJ + iJ2;
                    bLit2 = hex_exp_pixel<MODE>(acExpData, lOffset) != 0u;
                }
            }
        }
        // same counting as hitratio_multi_detector(): slot 2g (omega 1) and 2g+1 (omega 2)
        iPeakCnt += (int)bAll1 + (int)bAll2;
        iHitCnt  += (int)(bAll1 && bLit1) + (int)(bAll2 && bLit2);
    }

    // warp reduction of the two integer counts
    for (int iOffset = 16; iOffset > 0; iOffset >>= 1) {
        iPeakCnt += __shfl_down_sync(0xffffffffu, iPeakCnt, iOffset);
        iHitCnt  += __shfl_down_sync(0xffffffffu, iHitCnt,  iOffset);
    }
    if (iLane == 0) {
        aiPeakCnt[lOri] = iPeakCnt;
        // original: float accumulated 0/1 hits, divided by float(iPeakCnt)
        afHitRatio[lOri] = (iPeakCnt > 0) ? ((float)iHitCnt / (float)iPeakCnt) : 0.f;
    }
}

/*
 * Launch: block = (32 * warpsPerBlock, 1, 1), grid = (ceil(NVoxel*NOri / warpsPerBlock), 1)
 * afOrientation: NVoxel*NOrientation*9, voxel-major (same layout as simulation())
 * afVoxelPos:    NVoxel*3
 */
extern "C" __global__ void sim_hitratio_fused_u8(
        const int iNVoxel, const int iNOrientation, const int iNG, const int iNDet, const int iNRot,
        const float* __restrict__ afOrientation, const float* __restrict__ afVoxelPos,
        const float fBeamEnergy, const float fEtaLimit,
        const float* __restrict__ afDetInfo, const float* __restrict__ afG,
        const unsigned char* __restrict__ acExpData, const int iExpNK, const int iExpNJ,
        float* afHitRatio, int* aiPeakCnt)
{
    hex_fused_body<0>(iNVoxel, iNOrientation, iNG, iNDet, iNRot, afOrientation, afVoxelPos,
                      fBeamEnergy, fEtaLimit, afDetInfo, afG, acExpData, iExpNK, iExpNJ,
                      afHitRatio, aiPeakCnt);
}

extern "C" __global__ void sim_hitratio_fused_bits(
        const int iNVoxel, const int iNOrientation, const int iNG, const int iNDet, const int iNRot,
        const float* __restrict__ afOrientation, const float* __restrict__ afVoxelPos,
        const float fBeamEnergy, const float fEtaLimit,
        const float* __restrict__ afDetInfo, const float* __restrict__ afG,
        const unsigned char* __restrict__ acExpData, const int iExpNK, const int iExpNJ,
        float* afHitRatio, int* aiPeakCnt)
{
    hex_fused_body<1>(iNVoxel, iNOrientation, iNG, iNDet, iNRot, afOrientation, afVoxelPos,
                      fBeamEnergy, fEtaLimit, afDetInfo, afG, acExpData, iExpNK, iExpNJ,
                      afHitRatio, aiPeakCnt);
}

/*
 * Copy selected 3x3 matrices on the GPU (replaces the host round trip in
 * _gpu_select_orientations). afOut[r] = afIn[aiRow[r]], r < iNRow.
 */
extern "C" __global__ void gather_rows9(const float* __restrict__ afIn, const int* __restrict__ aiRow,
                                        float* afOut, const int iNRow)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < iNRow * 9) {
        int r = t / 9;
        int c = t - r * 9;
        afOut[t] = afIn[(long long)aiRow[r] * 9 + c];
    }
}
