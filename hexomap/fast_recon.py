#!/usr/bin/env python
"""
Faster drop-in reconstructor for HEXOMAP (APS nf-HEDM geometry).

    from hexomap.fast_recon import Reconstructor_GPU_Fast
    S = Reconstructor_GPU_Fast(gpuID=0)             # instead of reconstruction.Reconstructor_GPU
    S.load_config(c)
    S.serial_recon_multi_stage()

Same reconstruction algorithm, same physics. What is different:

1. Fused kernel (kernel_cuda/device_code_fused.cu): the forward diffraction
   simulation and the hit-ratio comparison run in one kernel, so the large
   per-peak intermediate arrays (J, K, omega, hit, rotation index) are never
   allocated, zeroed, written or read. The physics device functions
   GetScatteringOmegas() and GetPeak() are the unmodified ones from
   kernel_cuda/device_code.cu (the two files are compiled together).

2. No per-call GPU allocation: hit-ratio outputs are persistent buffers and
   small temporaries come from a PyCUDA memory pool.

3. Top-NSelect orientations are copied GPU->GPU (gather_rows9 kernel) instead
   of downloading the whole candidate set to the host and uploading it again.

4. Experimental peak map is built with vectorized NumPy instead of a Python
   loop over every peak, and is stored bit-packed on the GPU by default
   (expDataMode='bits', 8x less GPU memory, identical lookups; 'u8' = original layout).

5. Reduced .bin files are read with NumPy (no per-peak Python tuples) on a
   thread pool. Same values, same order, same overlap removal and threshold.

The random-number usage is unchanged (same generator, same number of draws in
the same order), so with the same seeds the search follows the same path.

Not covered here: the CHESS geometry (reconstruction_CHESS.py) still uses the
original kernels.
"""
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pycuda.driver as cuda
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule
from pycuda.tools import DeviceMemoryPool

import hexomap
import hexomap.reconstruction as _rc
from hexomap.reconstruction import Reconstructor_GPU
from hexomap.utility import load_kernel_code


def seed_everything(seed):
    """
    Make a reconstruction repeatable. Call BEFORE creating the reconstructor
    (the GPU random generator takes its seed from Python's `random` module when
    it is created) and before load_config (random filler orientations).
    """
    import random
    random.seed(seed)
    np.random.seed(seed)


# ------------------------------------------------------------------ fast .bin reading
_UFF_MAGIC = 0xFEEDBEEF


def _uff_header(buf, pos):
    """Parse one UFF block header (same fields as IntBin.ReadUFFHeader). Returns (header, new_pos)."""
    (magic,) = struct.unpack_from('I', buf, pos)
    if magic != _UFF_MAGIC:
        raise Exception('file is corrupted')
    blockType, dataFormat, numChildren, nameSize, dataSize, chunkNumber, totalChunks = \
        struct.unpack_from('HHHHIHH', buf, pos + 4)
    pos += 20
    h = {'BlockType': blockType, 'DataFormat': dataFormat, 'NumChildren': numChildren,
         'NameSize': nameSize, 'DataSize': dataSize, 'ChunkNumber': chunkNumber,
         'TotalChunks': totalChunks, 'BlockName': bytes(buf[pos:pos + nameSize])}
    return h, pos + nameSize


def read_i9_binary_fast(filename):
    """
    Drop-in for IntBin.ReadI9BinaryFiles: same file parsing, same checks, same
    returned values and dtypes (int64 x, int64 y, float64 intensity, int64 peak id),
    but decoded with np.frombuffer instead of struct.unpack into Python tuples.
    """
    with open(filename, 'rb') as f:
        buf = f.read()
    pos = 4                                    # float32 version header
    _, pos = _uff_header(buf, pos)             # main block
    pos += 5 * 4                               # child locations x4 + NumPeaks (unused, as original)
    h, pos = _uff_header(buf, pos)
    nElements = int((h['DataSize'] - h['NameSize']) / 2)

    def _take(pos, dtype, n):
        nbytes = np.dtype(dtype).itemsize * n
        if len(buf) - pos < nbytes:
            raise struct.error(f'unpack requires a buffer of {nbytes} bytes')
        return np.frombuffer(buf, dtype=dtype, count=n, offset=pos), pos + nbytes

    x, pos = _take(pos, '<u2', nElements)
    h, pos = _uff_header(buf, pos)
    if (h['DataSize'] - h['NameSize']) / 2 != nElements:
        raise Exception('Number of elements mismatch')
    y, pos = _take(pos, '<u2', nElements)
    h, pos = _uff_header(buf, pos)
    if (h['DataSize'] - h['NameSize']) / 4 != nElements:
        raise Exception('Number of elements mismatch')
    intensity, pos = _take(pos, '<f4', nElements)
    h, pos = _uff_header(buf, pos)
    if (h['DataSize'] - h['NameSize']) / 2 != nElements:
        raise Exception('Number of elements mismatch')
    try:
        peakID, pos = _take(pos, '<u2', nElements)
        peakID = peakID.astype(np.int64)
    except struct.error:
        print('errror reading peak id, assigning 0s.')
        peakID = np.zeros(nElements, dtype=np.int64)
    # dtypes as np.array() of the original tuples: Python int -> int64, Python float -> float64
    return x.astype(np.int64), y.astype(np.int64), intensity.astype(np.float64), peakID


def _load_one_bin(fName, intensity_threshold, remove_overlap):
    """Per-file part of __load_exp_data: returns (x, y) after overlap removal and threshold."""
    x, y, intensity, pid = read_i9_binary_fast(fName)
    if x.size == 0:
        return None
    if remove_overlap:
        # Same as np.unique(np.hstack([x, y]), return_index=True, axis=0): x, y are uint16,
        # so the row (x, y) maps one-to-one and in the same lexicographic order to x*65536+y.
        _, indices = np.unique(x * 65536 + y, return_index=True)
        x = x[indices]
        y = y[indices]
        intensity = intensity[indices]
    select = intensity > intensity_threshold
    return x[select], y[select]


class Reconstructor_GPU_Fast(Reconstructor_GPU):
    """
    Parameters (in addition to Reconstructor_GPU's):
        expDataMode: 'bits' one bit per pixel (default, 8x smaller on the GPU), or
                     'u8'   one byte per detector pixel (original layout).
        warpsPerBlock: orientations handled per CUDA block in the fused kernel.
        nLoadThreads: threads used to read the reduced .bin files.
    After a run, self.fastStats holds per-search-mode counters (calls, iterations,
    seconds waiting on the fused kernel + result copy, total seconds).
    """

    def __init__(self, rank=0, ctx=None, gpuID=None, expDataMode='bits', warpsPerBlock=4,
                 nLoadThreads=16):
        if expDataMode not in ('u8', 'bits'):
            raise ValueError("expDataMode must be 'u8' or 'bits'")
        # must be set before the parent __init__, which calls _init_gpu()
        self.expDataMode = expDataMode
        self.fusedWarpsPerBlock = int(warpsPerBlock)
        self.nLoadThreads = int(nLoadThreads)
        self.reset_fast_stats()
        self._hitD = None
        self._peakD = None
        self._outCapacity = 0
        super().__init__(rank=rank, ctx=ctx, gpuID=gpuID)

    # ------------------------------------------------------------------ setup
    def _init_gpu(self):
        super()._init_gpu()
        kdir = os.path.join(os.path.dirname(hexomap.__file__), 'kernel_cuda')
        src = (load_kernel_code(os.path.join(kdir, 'device_code.cu'))
               + '\n'
               + load_kernel_code(os.path.join(kdir, 'device_code_fused.cu')))
        # no_extern_c: the fused file uses templates; its kernels declare extern "C" themselves
        self.mod_fused = SourceModule(src, no_extern_c=True)
        self._fused_u8 = self.mod_fused.get_function('sim_hitratio_fused_u8')
        self._fused_bits = self.mod_fused.get_function('sim_hitratio_fused_bits')
        self._gather_rows9 = self.mod_fused.get_function('gather_rows9')
        self.memPool = DeviceMemoryPool()

    def _alloc(self, shape, dtype):
        return gpuarray.empty(shape, dtype, allocator=self.memPool.allocate)

    def _ensure_out(self, n):
        if n > self._outCapacity:
            cap = max(int(n), 2 * self._outCapacity)
            self._hitD = gpuarray.empty(cap, np.float32)
            self._peakD = gpuarray.empty(cap, np.int32)
            self._outCapacity = cap

    # ------------------------------------------------------------ statistics
    def reset_fast_stats(self):
        self.fastStats = {}

    def _stat(self, key, iters, gpuSeconds, totalSeconds, nOrien):
        st = self.fastStats.setdefault(key, {'calls': 0, 'iterations': 0, 'orientations': 0,
                                             'gpu_wait_s': 0.0, 'total_s': 0.0})
        st['calls'] += 1
        st['iterations'] += iters
        st['orientations'] += iters * nOrien
        st['gpu_wait_s'] += gpuSeconds
        st['total_s'] += totalSeconds

    # ------------------------------------------------------- reading .bin files
    def _load_exp_data_parallel(self, fInitials, digits, intensity_threshold, remove_overlap, lDetIdx, reverse):
        """Same output as __load_exp_data(_reverse): rows [det, rot, J, K] in det-major, file order."""
        if lDetIdx is None:
            lDetIdx = np.arange(self.NDet)
        jobs = []
        for i in range(self.NDet):
            for j in range(self.NRot):
                fName = fInitials + str(j).zfill(digits) + '.bin' + str(lDetIdx[i])
                rot = (self.NRot - j - 1) if reverse else j
                jobs.append((i, rot, fName))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, self.nLoadThreads)) as ex:
            results = list(ex.map(lambda job: _load_one_bin(job[2], intensity_threshold, remove_overlap), jobs))
        lDet, lRot, lJ, lK = [], [], [], []
        for (i, rot, _), r in zip(jobs, results):
            if r is None:
                continue
            x, y = r
            lJ.append(x)
            lK.append(y)
            lDet.append(np.full(x.size, i, dtype=np.float64))
            lRot.append(np.full(x.size, rot, dtype=np.float64))
        # float64 like the original (np.ones * index concatenated with int arrays)
        self.expData = np.stack([np.concatenate(lDet), np.concatenate(lRot),
                                 np.concatenate(lJ).astype(np.float64),
                                 np.concatenate(lK).astype(np.float64)], axis=1)
        print(f'\rexp data loaded, shape is: {self.expData.shape}. '
              f'({len(jobs)} files in {time.perf_counter() - t0:.1f} s, {self.nLoadThreads} threads)')

    def _Reconstructor_GPU__load_exp_data(self, fInitials, digits, intensity_threshold=0,
                                          remove_overlap=True, lDetIdx=None):
        self._load_exp_data_parallel(fInitials, digits, intensity_threshold, remove_overlap, lDetIdx, reverse=False)

    def _Reconstructor_GPU__load_exp_data_reverse(self, fInitials, digits, intensity_threshold=0,
                                                  remove_overlap=True, lDetIdx=None):
        self._load_exp_data_parallel(fInitials, digits, intensity_threshold, remove_overlap, lDetIdx, reverse=True)

    # ------------------------------------------------------- experimental data
    def _Reconstructor_GPU__cp_expdata_to_gpu(self):
        """
        Overrides the parent's private __cp_expdata_to_gpu (called by recon_prepare).
        Builds the same [NDet*NRot, NK, NJ] binary peak map as
        __create_acExpDataCpuRam, vectorized.
        """
        print(f'copy exp data to gpu memory (vectorized, mode={self.expDataMode}) ...')
        if self.expData.shape[1] != 4:
            raise ValueError('expdata shape should be n_peaks*4')
        if np.max(self.expData[:, 0]) > self.NDet - 1:
            raise ValueError('expData contains detector index out of bound')
        if np.max(self.expData[:, 1]) > self.NRot - 1:
            raise ValueError('expData contaisn rotation number out of bound')
        self.aiDetStartIdxH = [0]
        self.iExpDetImageSize = 0
        for i in range(self.NDet):
            self.iExpDetImageSize += self.NRot * self.detectors[i].NPixelJ * self.detectors[i].NPixelK
            if i < (self.NDet - 1):
                self.aiDetStartIdxH.append(self.iExpDetImageSize)
        self.aiDetStartIdxH = np.array(self.aiDetStartIdxH)
        maxNJ = int(max(d.NPixelJ for d in self.detectors[:self.NDet]))
        maxNK = int(max(d.NPixelK for d in self.detectors[:self.NDet]))
        self.iExpNK = maxNK
        self.iExpNJ = maxNJ
        self.iNPeak = np.int32(self.expData.shape[0])
        self.expData = self.expData.astype('int')

        det = self.expData[:, 0].astype(np.int64)
        rot = self.expData[:, 1].astype(np.int64)
        J = self.expData[:, 2].astype(np.int64)
        K = self.expData[:, 3].astype(np.int64)
        # same index rules as the original NumPy fancy indexing (negatives wrap, too large raises)
        for name, a, n in (('J', J, maxNJ), ('K', K, maxNK), ('rotation', rot, self.NRot)):
            if np.any(a >= n) or np.any(a < -n):
                raise IndexError(f'expData {name} index out of bounds for size {n}')
        J = np.where(J < 0, J + maxNJ, J)
        K = np.where(K < 0, K + maxNK, K)
        nSlice = self.NDet * self.NRot
        slc = det * self.NRot + rot
        slc = np.where(slc < 0, slc + nSlice, slc)
        offset = (slc * maxNK + K) * maxNJ + J
        nPixel = int(nSlice) * maxNK * maxNJ

        if self.expDataMode == 'u8':
            dense = np.zeros(nPixel, dtype=np.uint8)
            dense[offset] = 1
            self.acExpDataCpuRam = dense.reshape([nSlice, maxNK, maxNJ])
            self.acExpDataD = gpuarray.to_gpu(self.acExpDataCpuRam)
        else:
            offset = np.unique(offset)
            bits = np.zeros((nPixel + 7) // 8, dtype=np.uint8)
            np.bitwise_or.at(bits, offset >> 3, np.left_shift(1, offset & 7).astype(np.uint8))
            self.acExpDataCpuRam = None
            self.acExpDataD = gpuarray.to_gpu(bits)
            # the original (non-fused) hit-ratio kernel cannot read bit-packed data
            self.hitratio_func = None
        print(f'exp data on gpu: {self.acExpDataD.nbytes / 2**30:.3f} GiB, '
              f'{int(self.iNPeak)} peaks')

    # ----------------------------------------------------------- core kernels
    def _fused_launch(self, afVoxelPosD, rotMatD, NVoxel, NOrientation):
        """Run the fused kernel; results land in self._hitD[:n], self._peakD[:n]."""
        n = int(NVoxel) * int(NOrientation)
        self._ensure_out(n)
        func = self._fused_u8 if self.expDataMode == 'u8' else self._fused_bits
        wpb = self.fusedWarpsPerBlock
        func(np.int32(NVoxel), np.int32(NOrientation), np.int32(self.NG), np.int32(self.NDet),
             np.int32(self.NRot),
             rotMatD, afVoxelPosD, np.float32(self.energy), np.float32(self.etalimit),
             self.afDetInfoD, self.afGD,
             self.acExpDataD, np.int32(self.iExpNK), np.int32(self.iExpNJ),
             self._hitD, self._peakD,
             block=(32 * wpb, 1, 1), grid=((n + wpb - 1) // wpb, 1))
        return n

    def _download_results(self, afHitRatioH, aiPeakCntH):
        # synchronous copies on the default stream: they wait for the kernel
        cuda.memcpy_dtoh(afHitRatioH, self._hitD.gpudata)
        cuda.memcpy_dtoh(aiPeakCntH, self._peakD.gpudata)

    def _gather(self, srcD, rowIdx):
        """GPU-side replacement for reconstruction._gpu_select_orientations."""
        if getattr(srcD, 'dtype', np.float32) != np.float32:
            return _rc._gpu_select_orientations(srcD, rowIdx)
        rowIdx = np.ascontiguousarray(np.asarray(rowIdx).ravel(), dtype=np.int32)
        idxD = gpuarray.to_gpu(rowIdx, allocator=self.memPool.allocate)
        outD = self._alloc(rowIdx.size * 9, np.float32)
        n = rowIdx.size * 9
        self._gather_rows9(srcD, idxD, outD, np.int32(rowIdx.size),
                           block=(256, 1, 1), grid=((n + 255) // 256, 1))
        return outD

    def gen_random_matrix(self, matInD, NMatIn, NNeighbour, bound):
        """Same kernels and same random draws as the parent; buffers come from the pool."""
        eulerD = self._alloc(NMatIn * 3, np.float32)
        matOutD = self._alloc(NMatIn * NNeighbour * 9, np.float32)
        NBlock = 128
        self.mat_to_euler_ZXZ(matInD, eulerD, np.int32(NMatIn), block=(NBlock, 1, 1),
                              grid=((NMatIn - 1) // NBlock + 1, 1))
        afRandD = self._alloc(NNeighbour * NMatIn * 3, np.float32)
        self.randomGenerator.fill_uniform(afRandD)   # parent's gen_uniform = empty + fill_uniform
        self.rand_mat_neighb_from_euler(eulerD, matOutD, afRandD, np.float32(bound),
                                        grid=(NNeighbour, 1), block=(NMatIn, 1, 1))
        return matOutD

    # -------------------------------------------- overrides of the hot paths
    def unit_run_hitratio(self, afVoxelPosD, rotMatSearchD, NVoxel, NOrientation):
        n = self._fused_launch(afVoxelPosD, rotMatSearchD, NVoxel, NOrientation)
        afHitRatioH = np.empty(n, np.float32)
        aiPeakCntH = np.empty(n, np.int32)
        self._download_results(afHitRatioH, aiPeakCntH)
        return afHitRatioH, aiPeakCntH

    def single_voxel_recon(self, voxelIdx, afFZMatD, NSearchOrien, NIteration=10, BoundStart=0.3,
                           verbose=True, minRange=0.0005, twiddle=True):
        '''
        Same search as Reconstructor_GPU.single_voxel_recon:
            twiddle=True:  start from afFZMatD, then repeatedly sample around the best
                           NSelect orientations; range x1.5 on improvement, x0.5 otherwise,
                           stop when range < minRange.
            twiddle=False: NIteration rounds with range BoundStart * 0.5**i.
        '''
        tCall = time.perf_counter()
        gpuWait = [0.0]
        NSearchOrien = int(NSearchOrien)
        afVoxelPosD = gpuarray.to_gpu(self.voxelpos[voxelIdx, :].astype(np.float32),
                                      allocator=self.memPool.allocate)
        afHitRatioH = np.empty(NSearchOrien, np.float32)
        aiPeakCntH = np.empty(NSearchOrien, np.int32)

        def _search(rotMatSearchD):
            t0 = time.perf_counter()
            self._fused_launch(afVoxelPosD, rotMatSearchD, 1, NSearchOrien)
            self._download_results(afHitRatioH, aiPeakCntH)
            gpuWait[0] += time.perf_counter() - t0
            idx = np.argsort(afHitRatioH)[:-(self.NSelect + 1):-1]  # largest hit ratio first
            return idx, self._gather(rotMatSearchD, idx)

        rangeTmp = BoundStart
        bestHitRatioTmp = 0
        i = 0
        if twiddle:
            while rangeTmp > minRange:
                if i == 0:
                    rotMatSearchD = afFZMatD          # read-only, no copy needed
                else:
                    rotMatSearchD = self.gen_random_matrix(maxMatD, self.NSelect,
                                                           NSearchOrien // self.NSelect + 1, rangeTmp)
                maxHitratioIdx, maxMatD = _search(rotMatSearchD)
                if afHitRatioH[maxHitratioIdx[0]] > bestHitRatioTmp:
                    rangeTmp *= 1.5
                    bestHitRatioTmp = afHitRatioH[maxHitratioIdx[0]]
                else:
                    rangeTmp *= 0.5
                del rotMatSearchD
                i += 1
        else:
            for i in range(NIteration):
                if i == 0:
                    rotMatSearchD = afFZMatD
                else:
                    rotMatSearchD = self.gen_random_matrix(maxMatD, self.NSelect,
                                                           NSearchOrien // self.NSelect + 1,
                                                           BoundStart * (0.5 ** i))
                maxHitratioIdx, maxMatD = _search(rotMatSearchD)
                del rotMatSearchD

        maxMat = maxMatD.get().reshape([-1, 3, 3])
        if verbose:
            np.set_printoptions(precision=4)
            sys.stdout.write('\rNiter: {6:02d}, vIdx: {0:07d}, prog: {4:07d}/{5:07d}, conf: {1:04f}, pkcnt: {2}, euler: {3}'.format(
                voxelIdx, afHitRatioH[maxHitratioIdx[0]], aiPeakCntH[maxHitratioIdx[0]],
                np.array(_rc.Mat2EulerZXZ(maxMat[0, :, :])) / np.pi * 180,
                len(self.voxelIdxStage0), self.NTotalVoxel2Recon, i))
            sys.stdout.flush()
        self.voxelAcceptedMat[voxelIdx, :, :] = _rc.Orien2FZ(maxMat[0, :, :], self.sample.symtype)[0]
        self.voxelHitRatio[voxelIdx] = afHitRatioH[maxHitratioIdx[0]]
        key = (f'twiddle, {NSearchOrien} orientations' if twiddle
               else f'fixed {NIteration} iterations, {NSearchOrien} orientations')
        self._stat(key, (i + 1) if not twiddle else i, gpuWait[0], time.perf_counter() - tCall, NSearchOrien)
