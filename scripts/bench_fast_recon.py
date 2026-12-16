#!/usr/bin/env python
"""
Validate and benchmark hexomap.fast_recon against the original reconstructor.

    python scripts/bench_fast_recon.py all            # everything below, on the built-in gold demo
    python scripts/bench_fast_recon.py kernel         # kernel-level equivalence + timing
    python scripts/bench_fast_recon.py e2e --impl orig --out orig.npz
    python scripts/bench_fast_recon.py e2e --impl fast --out fast.npz
    python scripts/bench_fast_recon.py compare orig.npz fast.npz

Common options:
    -c/--config CONFIG.yml|h5   (default: the gold demo used by `python -m hexomap`)
    --micsize 40 40 --voxelsize 0.002   override reconstruction grid (bigger = better benchmark)
    -g/--gpu 0   --seed 1234

What "equivalent" means here:
  kernel: hit ratio and peak count for the same voxel/orientation must match exactly
          (a handful of 1-pixel flips could come from compiler floating-point
          contraction differences; they are counted and reported, not hidden).
  search: same seed -> same best orientation and hit ratio per voxel.
  e2e:    same seed -> same reconstructed map; misorientation statistics reported.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

DEMO_H5 = 'examples/johnson_aug18_demo/demo_gold_twiddle_3.h5'
DEMO_BIN = 'examples/johnson_aug18_demo/Au_reduced_1degree/Au_int_1degree_suter_aug18_z'


# ---------------------------------------------------------------- helpers
def load_cfg(args):
    import hexomap
    from hexomap import config
    root = os.path.abspath(os.path.join(hexomap.__file__, '../..'))
    if args.config:
        c = config.Config().load(args.config)
    else:
        c = config.Config().load(os.path.join(root, DEMO_H5))
        c.fileBin = os.path.join(root, DEMO_BIN)
        c.micVoxelSize = 0.005
        c.micsize = [15, 15]
    if args.micsize:
        c.micsize = list(args.micsize)
    if args.voxelsize:
        c.micVoxelSize = args.voxelsize
    return c


def make_recon(impl, args, **kw):
    from hexomap.fast_recon import seed_everything
    seed_everything(args.seed)
    if impl == 'orig':
        from hexomap.reconstruction import Reconstructor_GPU
        return Reconstructor_GPU(gpuID=args.gpu)
    from hexomap.fast_recon import Reconstructor_GPU_Fast
    return Reconstructor_GPU_Fast(gpuID=args.gpu, expDataMode=args.expdata, **kw)


def misorientation_deg(m0, m1, symMat):
    """Same formula as the misorien CUDA kernel: min over symmetry ops of acos((tr(M0 S M1^T)-1)/2)."""
    m0 = m0.reshape(-1, 3, 3).astype(np.float64)
    m1 = m1.reshape(-1, 3, 3).astype(np.float64)
    t = np.einsum('nij,sjk,nlk->nsil', m0, symMat, m1)
    tr = np.trace(t, axis1=2, axis2=3)
    c = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(c).min(axis=1))


class StageTimer:
    """Wraps reconstructor methods with wall-clock timers (inclusive of nested calls)."""
    NAMES = ['single_voxel_recon', 'flood_fill', 'post_process', 'unit_run_hitratio',
             'gen_random_matrix', 'recon_prepare', 'serial_recon_multi_stage']

    def __init__(self, obj):
        self.t = {n: 0.0 for n in self.NAMES}
        self.n = {n: 0 for n in self.NAMES}
        for name in self.NAMES:
            f = getattr(obj, name)
            setattr(obj, name, self._wrap(name, f))

    def _wrap(self, name, f):
        def g(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.t[name] += time.perf_counter() - t0
                self.n[name] += 1
        return g

    def report(self):
        return {n: {'seconds': round(self.t[n], 4), 'calls': self.n[n]} for n in self.NAMES}


def gpu_time(fn, ctx, nrep):
    ctx.synchronize()
    fn()  # warm-up
    ctx.synchronize()
    t0 = time.perf_counter()
    for _ in range(nrep):
        fn()
    ctx.synchronize()
    return (time.perf_counter() - t0) / nrep


# ------------------------------------------------------------ kernel tests
def cmd_kernel(args):
    import pycuda.driver as cuda
    import pycuda.gpuarray as gpuarray
    from hexomap.reconstruction import Reconstructor_GPU, _alloc_sim_buffers, _free_gpu_buffer
    from hexomap.past import generate_random_rot_mat

    c = load_cfg(args)
    S = make_recon('fast', args)
    S.expDataMode = 'u8'          # kernel tests start from the byte layout
    S.load_config(c)
    print(f'\nNG={S.NG}, NDet={S.NDet}, NRot={S.NRot}, searchBatchSize={S.searchBatchSize}, '
          f'NSelect={S.NSelect}')
    out = {'NG': int(S.NG), 'NDet': int(S.NDet), 'NRot': int(S.NRot),
           'searchBatchSize': int(S.searchBatchSize)}

    # ---- 0a. reading the .bin files: fast parallel loader == original loader
    S.recon_prepare(c.reverseRot, bReloadExpData=True, clearCpuMemory=False)
    edFast = S.expData.copy()
    loader = (Reconstructor_GPU._Reconstructor_GPU__load_exp_data_reverse if c.reverseRot
              else Reconstructor_GPU._Reconstructor_GPU__load_exp_data)
    t0 = time.perf_counter()
    loader(S, S.expDataInitial, S.expdataNDigit, S.intensity_threshold, lDetIdx=S.detIdx)
    tOrigLoad = time.perf_counter() - t0
    edOrig = S.expData
    edOrig[:, 2:4] = edOrig[:, 2:4] * S.detScale
    sameLoad = np.array_equal(edFast, edOrig.astype('int'))
    print(f'\n[bin files] fast loader == original loader: {sameLoad}  '
          f'(original loader alone took {tOrigLoad:.1f} s)')
    out['loader_equal'] = bool(sameLoad)
    out['orig_loader_s'] = tOrigLoad
    S.expData = edFast
    # ---- 0b. experimental peak map: vectorized builder == original loop
    denseFast = S.acExpDataCpuRam.copy()
    S._Reconstructor_GPU__create_acExpDataCpuRam()          # original per-peak loop
    same = np.array_equal(denseFast, S.acExpDataCpuRam)
    S.expDataMode = 'bits'
    S._Reconstructor_GPU__cp_expdata_to_gpu()
    bitsFast = S.acExpDataD.get()
    bitsRef = np.packbits(denseFast.ravel(), bitorder='little')
    sameBits = np.array_equal(bitsFast, bitsRef)
    S.expDataMode = 'u8'
    S._Reconstructor_GPU__cp_expdata_to_gpu()                # back to bytes for the tests below
    S.hitratio_func = S.mod.get_function('hitratio_multi_detector')
    print(f'[peak map] vectorized == original loop: {same};  bit-packed == packbits(bytes): {sameBits}')
    out['expdata_equal'] = bool(same and sameBits)
    S.expData = None
    S.acExpDataCpuRam = None
    bitsD = gpuarray.to_gpu(bitsRef)

    def run_fast_bits(posD, matD, nv, no):
        saved = S.acExpDataD
        S.acExpDataD, S.expDataMode = bitsD, 'bits'
        try:
            return S.unit_run_hitratio(posD, matD, nv, no)
        finally:
            S.acExpDataD, S.expDataMode = saved, 'u8'

    def compare(tag, ref, new):
        h0, p0 = ref
        h1, p1 = new
        nh = int(np.sum(h0 != h1))
        npk = int(np.sum(p0 != p1))
        md = float(np.max(np.abs(h0 - h1))) if h0.size else 0.0
        ok = nh == 0 and npk == 0
        print(f'  {tag:34s} n={h0.size:8d}  hit-ratio mismatches={nh:6d}  '
              f'peak-count mismatches={npk:6d}  max|diff|={md:.3g}  {"OK" if ok else "CHECK"}')
        return {'n': int(h0.size), 'hit_mismatch': nh, 'peak_mismatch': npk, 'max_abs_diff': md}

    # ---- 1. FZ batch at single voxels (stage-0 search)
    vox = np.where(S.voxelMask.ravel() == 1)[0]
    rng = np.random.default_rng(args.seed)
    vox = rng.choice(vox, size=min(8, vox.size), replace=False)
    out['fz_batch'] = []
    print('[kernel] fundamental-zone batch, one voxel at a time:')
    for v in vox:
        posD = gpuarray.to_gpu(S.voxelpos[v].astype(np.float32))
        ref = Reconstructor_GPU.unit_run_hitratio(S, posD, S.afFZMatD, 1, S.searchBatchSize)
        new = S.unit_run_hitratio(posD, S.afFZMatD, 1, S.searchBatchSize)
        newb = run_fast_bits(posD, S.afFZMatD, 1, S.searchBatchSize)
        r = compare(f'voxel {v} (u8)', ref, new)
        r['bits'] = compare(f'voxel {v} (bits)', ref, newb)
        r['max_hit_ratio'] = float(ref[0].max())
        out['fz_batch'].append(r)

    # ---- 2. many voxels x random orientations (flood-fill / post-process style)
    NV, NO = 256, 64
    vsel = rng.choice(np.where(S.voxelMask.ravel() == 1)[0], size=NV, replace=True)
    posD = gpuarray.to_gpu(S.voxelpos[vsel].astype(np.float32))
    matD = gpuarray.to_gpu(np.asarray(generate_random_rot_mat(NV * NO), dtype=np.float32))
    print('[kernel] many voxels x random orientations:')
    ref = Reconstructor_GPU.unit_run_hitratio(S, posD, matD, NV, NO)
    out['multi_voxel'] = compare(f'{NV} voxels x {NO} orientations', ref, S.unit_run_hitratio(posD, matD, NV, NO))

    # ---- 3. timing: original inner loop (as in single_voxel_recon) vs fused
    N = int(S.searchBatchSize)
    posD = gpuarray.to_gpu(S.voxelpos[vox[0]].astype(np.float32))
    bufs = _alloc_sim_buffers(N * S.NG * 2 * S.NDet)
    hitD = cuda.mem_alloc(N * 4)
    pkD = cuda.mem_alloc(N * 4)
    hH = np.empty(N, np.float32)
    pH = np.empty(N, np.int32)

    def orig_inner():
        aiJD, aiKD, afOmegaD, abHitD, aiRotND = bufs
        S.sim_func(aiJD, aiKD, afOmegaD, abHitD, aiRotND, np.int32(1), np.int32(N), np.int32(S.NG),
                   np.int32(S.NDet), S.afFZMatD, posD, np.float32(S.energy), np.float32(S.etalimit),
                   S.afDetInfoD, S.afGD, grid=(1, N), block=(S.NG, 1, 1))
        S.hitratio_func(np.int32(1), np.int32(N), np.int32(S.NG), S.afDetInfoD, np.int32(S.NDet),
                        np.int32(S.NRot), aiJD, aiKD, aiRotND, abHitD, hitD, pkD, S.acExpDataD,
                        np.int32(S.iExpNK), np.int32(S.iExpNJ),
                        block=(16, 1, 1), grid=((N - 1) // 16 + 1, 1))
        S.ctx.synchronize()
        cuda.memcpy_dtoh(hH, hitD)
        cuda.memcpy_dtoh(pH, pkD)

    def orig_full():   # what single_voxel_recon pays per call incl. allocation + zeroing
        b = _alloc_sim_buffers(N * S.NG * 2 * S.NDet)
        for x in b:
            _free_gpu_buffer(x)
        orig_inner()

    def fused():
        S._fused_launch(posD, S.afFZMatD, 1, N)
        S._download_results(hH, pH)

    def fused_bits():
        saved = S.acExpDataD
        S.acExpDataD, S.expDataMode = bitsD, 'bits'
        try:
            fused()
        finally:
            S.acExpDataD, S.expDataMode = saved, 'u8'

    nrep = args.nrep
    t = {
        'orig_inner_loop_ms': 1e3 * gpu_time(orig_inner, S.ctx, nrep),
        'orig_with_alloc_ms': 1e3 * gpu_time(orig_full, S.ctx, nrep),
        'fused_u8_ms': 1e3 * gpu_time(fused, S.ctx, nrep),
        'fused_bits_ms': 1e3 * gpu_time(fused_bits, S.ctx, nrep),
    }
    for wpb in (1, 2, 4, 8):
        S.fusedWarpsPerBlock = wpb
        t[f'fused_u8_wpb{wpb}_ms'] = 1e3 * gpu_time(fused, S.ctx, nrep)
    S.fusedWarpsPerBlock = 4
    print(f'[timing] one search iteration over {N} orientations (mean of {nrep}):')
    for k, v in t.items():
        print(f'  {k:24s} {v:9.3f} ms')
    print(f'  speed-up (orig inner loop / fused u8): {t["orig_inner_loop_ms"] / t["fused_u8_ms"]:.1f}x')
    out['timing'] = t

    # ---- 4. full single-voxel search, same random stream
    print('[search] single_voxel_recon, same seed, original vs fast:')
    out['search'] = []
    for v in vox[:4]:
        res = {}
        for impl in ('orig', 'fast'):
            np.random.seed(args.seed + int(v))
            from pycuda.curandom import MRG32k3aRandomNumberGenerator
            S.randomGenerator = MRG32k3aRandomNumberGenerator()
            t0 = time.perf_counter()
            if impl == 'orig':
                Reconstructor_GPU.single_voxel_recon(S, v, S.afFZMatD, S.searchBatchSize, verbose=False,
                                                     NIteration=S.NIteration, BoundStart=S.BoundStart)
            else:
                S.single_voxel_recon(v, S.afFZMatD, S.searchBatchSize, verbose=False,
                                     NIteration=S.NIteration, BoundStart=S.BoundStart)
            dt = time.perf_counter() - t0
            res[impl] = (S.voxelAcceptedMat[v].copy(), float(S.voxelHitRatio[v]), dt)
        mis = float(misorientation_deg(res['orig'][0], res['fast'][0], S.symMat)[0])
        print(f'  voxel {v:6d}: conf orig={res["orig"][1]:.4f} fast={res["fast"][1]:.4f}  '
              f'misorientation={mis:.2e} deg  time orig={res["orig"][2]:.3f}s fast={res["fast"][2]:.3f}s')
        out['search'].append({'voxel': int(v), 'conf_orig': res['orig'][1], 'conf_fast': res['fast'][1],
                              'misorientation_deg': mis, 'time_orig_s': res['orig'][2],
                              'time_fast_s': res['fast'][2]})
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1, default=float)
    return out


# ---------------------------------------------------------------- e2e run
def cmd_e2e(args):
    import pycuda.driver as cuda
    c = load_cfg(args)
    S = make_recon(args.impl, args)
    timer = StageTimer(S)
    t0 = time.perf_counter()
    S.load_config(c)
    tLoad = time.perf_counter() - t0
    S.squareMicOutFile = os.path.splitext(args.out)[0] + '_mic.npy'
    t0 = time.perf_counter()
    S.serial_recon_multi_stage(enablePostProcess=not args.no_post, verbose=False)
    S.ctx.synchronize()
    tRecon = time.perf_counter() - t0
    free, total = cuda.mem_get_info()
    rep = {'impl': args.impl, 'load_s': tLoad, 'recon_s': tRecon, 'stages': timer.report(),
           'gpu_mem_used_GiB': (total - free) / 2**30, 'NFloodFill': int(S.NFloodFill),
           'NPostVoxelVisited': int(getattr(S, 'NPostVoxelVisited', 0)),
           'micsize': list(map(int, S.squareMicData.shape[:2])),
           'fastStats': getattr(S, 'fastStats', None)}
    np.savez(args.out, mat=S.voxelAcceptedMat, hit=S.voxelHitRatio, mask=S.voxelMask,
             symMat=S.symMat, shape=np.array(S.squareMicData.shape[:2]), report=json.dumps(rep))
    print('\n' + json.dumps(rep, indent=1))
    return rep


def cmd_compare(args):
    a = np.load(args.a)
    b = np.load(args.b)
    ra, rb = json.loads(str(a['report'])), json.loads(str(b['report']))
    m = a['mask'].ravel() == 1
    mis = misorientation_deg(a['mat'][m], b['mat'][m], a['symMat'])
    dh = np.abs(a['hit'][m] - b['hit'][m])
    print(f'\n=== compare {args.a} ({ra["impl"]}) vs {args.b} ({rb["impl"]}) on {m.sum()} voxels')
    print(f'identical orientation (mis < 1e-4 deg): {np.mean(mis < 1e-4) * 100:6.2f} %')
    for thr in (0.01, 0.1, 0.5, 1.0):
        print(f'misorientation < {thr:4} deg:            {np.mean(mis < thr) * 100:6.2f} %')
    print(f'median / 99th pct / max misorientation: {np.median(mis):.3g} / '
          f'{np.percentile(mis, 99):.3g} / {mis.max():.3g} deg')
    print(f'identical hit ratio: {np.mean(dh == 0) * 100:6.2f} %   mean conf {a["hit"][m].mean():.4f} vs '
          f'{b["hit"][m].mean():.4f}   max |d conf| {dh.max():.4f}')
    print(f'reconstruction time: {ra["recon_s"]:.2f} s vs {rb["recon_s"]:.2f} s  '
          f'-> {ra["recon_s"] / rb["recon_s"]:.2f}x')
    print('stage (inclusive seconds)        ' + f'{ra["impl"]:>10s} {rb["impl"]:>10s}')
    for k in ra['stages']:
        print(f'  {k:30s} {ra["stages"][k]["seconds"]:10.2f} {rb["stages"][k]["seconds"]:10.2f}'
              f'   ({ra["stages"][k]["calls"]} calls)')
    print(f'GPU memory in use at end: {ra["gpu_mem_used_GiB"]:.2f} vs {rb["gpu_mem_used_GiB"]:.2f} GiB')
    print(f'load time: {ra["load_s"]:.1f} s vs {rb["load_s"]:.1f} s')
    for r in (ra, rb):
        if r.get('fastStats'):
            print(f'search breakdown ({r["impl"]}):')
            print(f'  {"mode":45s} {"calls":>7s} {"iter/call":>9s} {"GPU wait s":>10s} {"total s":>9s} {"other %":>7s}')
            for k, v in r['fastStats'].items():
                other = 100 * (1 - v['gpu_wait_s'] / v['total_s']) if v['total_s'] else 0
                print(f'  {k:45s} {v["calls"]:7d} {v["iterations"] / max(v["calls"], 1):9.1f} '
                      f'{v["gpu_wait_s"]:10.2f} {v["total_s"]:9.2f} {other:6.0f}%')


def cmd_all(args):
    me = os.path.abspath(__file__)
    common = ['--seed', str(args.seed), '-g', str(args.gpu), '--expdata', args.expdata]
    if args.config:
        common += ['-c', args.config]
    if args.micsize:
        common += ['--micsize'] + [str(x) for x in args.micsize]
    if args.voxelsize:
        common += ['--voxelsize', str(args.voxelsize)]
    # separate processes: one CUDA context each, nothing shared between runs
    subprocess.run([sys.executable, me, 'kernel', '--json', 'bench_kernel.json'] + common, check=True)
    for impl in ('orig', 'fast'):
        subprocess.run([sys.executable, me, 'e2e', '--impl', impl, '--out', f'bench_{impl}.npz'] + common,
                       check=True)
    ns = argparse.Namespace(a='bench_orig.npz', b='bench_fast.npz')
    cmd_compare(ns)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['all', 'kernel', 'e2e', 'compare'])
    p.add_argument('files', nargs='*', help='for compare: two .npz files')
    p.add_argument('-c', '--config', default=None)
    p.add_argument('-g', '--gpu', type=int, default=0)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--micsize', type=int, nargs=2, default=None)
    p.add_argument('--voxelsize', type=float, default=None)
    p.add_argument('--impl', choices=['orig', 'fast'], default='fast')
    p.add_argument('--expdata', choices=['u8', 'bits'], default='bits')
    p.add_argument('--out', default='bench_out.npz')
    p.add_argument('--json', default=None)
    p.add_argument('--nrep', type=int, default=20)
    p.add_argument('--no-post', action='store_true')
    args = p.parse_args()
    if args.cmd == 'kernel':
        cmd_kernel(args)
    elif args.cmd == 'e2e':
        cmd_e2e(args)
    elif args.cmd == 'compare':
        if len(args.files) != 2:
            p.error('compare needs two .npz files')
        cmd_compare(argparse.Namespace(a=args.files[0], b=args.files[1]))
    else:
        cmd_all(args)


if __name__ == '__main__':
    main()
