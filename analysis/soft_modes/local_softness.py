# =============================================================
# analysis/soft_modes/local_softness.py -- per-atom, per-frame softness from the
# local (moving-window) PCA
#
# The local PCA (local_pca.py) decomposes the covariance of every window (a centre
# atom and its neighbours) but stores no per-atom softness. This module defines one,
# with exactly the conventions of the full-system softness_trajectory() (modes.py),
# so that the two (T, N) series can be put through the same comparisons.
#
# DEFINITION. For a window w (n atoms, K = n*D coordinates) and a frame t:
#     X_w(t) = the frames 0..t of the window's columns of the mass-weighted displacement
#              matrix (displacements from the TIME-AVERAGED structure of the whole
#              trajectory, as in softness_trajectory() and local_pca())
#     C_w(t) = X_w(t)^T X_w(t) / (t + 1)      K x K
#     C_w(t) v_n = lambda_n v_n               ALL K modes (no n_soft_modes cap, as in
#                                             softness_trajectory() with n_soft_modes=None)
#     p^w_{i,n}(t) = sum_d (v_n[i,d])^2       real-space share of mode n on atom i of the
#                                             window: the mass weighting is undone and the
#                                             vector re-normalised (modes.atom_softness_scores)
#     s^w_i(t) = sum_n lambda_n p^w_{i,n}(t)  softness of atom i inside window w
# and the softness of atom i at frame t is the mean of s^w_i(t) over EVERY window that
# contains it (its own window and the windows of its neighbours):
#     S_i(t) = (1 / n_i) sum_{w : i in w} s^w_i(t),     n_i = number of windows containing i
# Atoms that are in no window (windows of a spacing > 1 between the centre atoms may not
# cover every atom) get NaN.
#
# CHECK. For a single window holding all atoms, S_i(t) is the softness of
# softness_trajectory(n_soft_modes=None) (verified by the test of this module).
#
# COMPUTATION. X_w(t)^T X_w(t) is kept as a running sum (one frame added per step),
# and groups of windows are processed by parallel threads
# (config.LOCAL_SOFTNESS_WORKERS); the groups are added up in window order.
# This is one 90 x 90 eigendecomposition per window and frame (52 million at 10400 windows and 5001 frames):
# hours, not a plotting step. It prints its progress with an estimate of the time left, and with `checkpoint`
# the running result is saved to a file: a stopped run goes on from there, a finished one is read back.
# It needs ONE thread per numeric library: with several BLAS / OpenMP threads inside every worker the same
# decomposition took 100 times longer on the home PC (WSL2). Before the run a speed check times the decomposition
# with all workers at once and stops with a message if it is much too slow (see _speed_check).
# =============================================================

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from analysis.soft_modes.local_pca import window_columns
from analysis.soft_modes.pca_reliability import _flat
from config import LOCAL_SOFTNESS_WORKERS, PROGRESS_REPORT_EVERY_S


def _available_cores():
    """CPU cores this process may use (respects e.g. the cores of a SLURM job)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _hms(seconds):
    h, rest = divmod(int(round(seconds)), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _worker_init():
    """Runs once in every worker thread: one thread for the BLAS and the OpenMP of this thread.
    (The OpenMP setting belongs to the thread that sets it: the limit that the main thread sets around the pool does
    not reach the workers. The object is not kept, so nothing is restored afterwards.)"""
    threadpool_limits(limits=1)


def _threads_text():
    return ", ".join(f"{i['internal_api']} {i['num_threads']}" for i in threadpool_info()) or "none found"


def _speed_check(workers, K, runs=5, max_ms=20.0):
    """
    Time of one K x K eigendecomposition with all `workers` threads decomposing at once, as in the real run.
    Returns (ms per decomposition, cores kept busy). Raises RuntimeError if it is slower than `max_ms` (a healthy
    machine needs 0.5 - 3 ms for 90 x 90): at 20 ms the whole run would take more than a day and a half.
    """
    rng = np.random.default_rng(0)
    A = rng.normal(size=(K, K))
    M = A @ A.T / K + 0.01 * np.eye(K)

    def work(_):
        np.linalg.eigh(M)                                           # first call: set-up of the library
        t0 = time.perf_counter()
        for _ in range(runs):
            np.linalg.eigh(M)
        return (time.perf_counter() - t0) / runs

    c0, w0 = os.times(), time.perf_counter()
    with ThreadPoolExecutor(workers, initializer=_worker_init) as pool:
        per = list(pool.map(work, range(workers)))
    wall = time.perf_counter() - w0
    c1 = os.times()
    busy = ((c1.user + c1.system) - (c0.user + c0.system)) / max(wall, 1e-9)
    ms = 1000.0 * float(np.mean(per))
    if ms > max_ms:
        names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        raise RuntimeError(
            f"one {K} x {K} eigendecomposition takes {ms:.0f} ms with {workers} threads at once (busy cores: {busy:.0f}); "
            f"a healthy machine needs 0.5 - 3 ms, so the run would take more than a day and a half. The numeric "
            f"libraries use several threads inside every worker (threads now: {_threads_text()}). Start python with "
            f"one thread per library, e.g.:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python ...   "
            f"(set now: {', '.join(f'{k}={os.environ.get(k)}' for k in names)})")
    return ms, busy


def _signature(X, windows, chunk):
    """Short text that changes with the data, the windows and the batch size (a checkpoint is only used if it matches)."""
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(windows).tobytes())
    h.update(np.ascontiguousarray(X[::50, ::50]).tobytes())
    return f"{X.shape}|{windows.shape}|{chunk}|{h.hexdigest()}"


def _save_checkpoint(path, sums, n_done, signature):
    """Written to a temporary file first, so that a run stopped while writing leaves the previous checkpoint intact."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, sums=sums, n_done=n_done, signature=signature)
    os.replace(tmp, path)


def _load_checkpoint(path, shape, signature):
    """(sums, n_done) of a checkpoint made for the same data, windows and chunk; None if there is none or it does not match."""
    if not os.path.exists(path):
        return None
    try:
        with np.load(path) as z:
            if str(z["signature"]) != signature or z["sums"].shape != shape:
                print(f"  local softness: {path} belongs to other data or windows -- ignored, computed again")
                return None
            return z["sums"].copy(), int(z["n_done"])
    except Exception as e:                                          # e.g. a file that is cut off
        print(f"  local softness: {path} could not be read ({type(e).__name__}: {e}) -- ignored, computed again")
        return None


def local_softness_trajectory(u, masses, windows, chunk=64, workers=LOCAL_SOFTNESS_WORKERS,
                              checkpoint=None, report_every=PROGRESS_REPORT_EVERY_S, checkpoint_every=600.0):
    """
    Per-atom, per-frame softness of the local PCA, averaged over all windows that contain the atom
    (see the file header for the definition).

    Parameters
    ----------
    u : (T, N, D) centred displacements (utils.compute_displacements(); the array given to local_pca()).
    masses : (N,) or None -- mass weighting exactly as modes_from_displacements() / local_pca().
    windows : (n_windows, n) atom indices of every window (local_pca_analysis(...)["windows"]).
    chunk : windows diagonalised per batch (memory only).
    workers : threads working on different batches at the same time; None = all available cores.
        Every thread holds the T x chunk x n values of its batch (77 MB at 5001 frames, chunk 64, n 30).
    checkpoint : path of an .npz file or None. The running sum over the finished batches is written there (at most
        every `checkpoint_every` seconds, and at the end); a file made for the same data, windows and chunk is read
        back first, so a stopped run goes on after its last checkpoint and a finished one returns at once. The numbers
        are the same as without a checkpoint (the batches are always added up in the same order).
    report_every : seconds between two progress lines (the first one comes after 30 s at the latest).

    Returns
    -------
    softness_series : (T, N) array, row t = softness at frame t from the frames 0..t (NaN: atom in no window)
    n_windows : (N,) number of windows that contain each atom
    """
    u = np.asarray(u, dtype=float)
    T, N, D = u.shape
    windows = np.asarray(windows, dtype=int)
    if windows.ndim != 2:
        raise ValueError("windows must be a (n_windows, n_atoms_per_window) integer array")
    n_win, n = windows.shape
    K = n * D

    X = _flat(u, masses)                                            # (T, N*D)
    cols = window_columns(windows, D)                               # (n_win, K)
    sqrt_m = np.ones(N * D) if masses is None else np.repeat(np.sqrt(np.asarray(masses, dtype=float)), D)

    n_windows = np.bincount(windows.ravel(), minlength=N)
    starts = list(range(0, n_win, chunk))
    n_batches = len(starts)
    workers = max(1, workers or _available_cores())
    sig = _signature(X, windows, chunk)

    sums, n_done = None, 0                                          # n_done: batches added to `sums` (always the first n_done)
    if checkpoint is not None:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint)), exist_ok=True)
        saved = _load_checkpoint(checkpoint, (T, N), sig)
        if saved is not None:
            sums, n_done = saved
            print(f"  local softness: {checkpoint}: {n_done} of {n_batches} batches finished already"
                  + ("" if n_done < n_batches else " -- result read back"), flush=True)
    if sums is None:
        sums = np.zeros((T, N))

    stop = threading.Event()
    progress = np.zeros(n_batches, dtype=np.int64)                  # frames finished in every batch (read for the report)
    progress[:n_done] = T

    def batch_softness(b):
        """(T, c, n) softness of every atom of the windows of batch b at every frame."""
        c = cols[starts[b]:starts[b] + chunk]
        sm = sqrt_m[c][:, :, None]                                  # (c, K, 1)
        S = np.zeros((len(c), K, K))                                # running X_w(t)^T X_w(t)
        s_w = np.empty((T, len(c), n))
        for t in range(T):
            if stop.is_set():                                       # the run was interrupted: do not go on
                return None
            x = X[t, c]                                             # (c, K): frame t of every window
            S += x[:, :, None] * x[:, None, :]
            lam, V = np.linalg.eigh(S / (t + 1))                    # C_w(t), (c, K, K)
            lam = np.maximum(lam, 0.0)
            Vr = V / sm                                             # real-space vectors (mass weighting undone)
            Vr = Vr / np.linalg.norm(Vr, axis=1, keepdims=True)
            p = (Vr.reshape(len(c), n, D, K) ** 2).sum(axis=2)      # (c, n, K), sums to 1 over atoms
            s_w[t] = (p * lam[:, None, :]).sum(axis=2)              # (c, n) softness of every window atom
            progress[b] = t + 1
        return s_w

    t_start = time.time()
    frames_at_start = int(progress.sum())
    state = {"next_report": t_start + min(30.0, report_every), "last_checkpoint": t_start}

    def report():
        elapsed = time.time() - t_start
        frames = int(progress.sum())
        rate = (frames - frames_at_start) / max(elapsed, 1e-9)      # frames of this run per second
        eta = _hms((n_batches * T - frames) / rate) if rate > 0 else "?"
        print(f"  local softness: {100 * frames / (n_batches * T):5.1f} %  ({int((progress == T).sum())} of {n_batches} "
              f"batches finished, {workers} threads)  elapsed {_hms(elapsed)}  time left about {eta}", flush=True)

    def wait_for(future):
        """The result of the future; the progress line is printed on the way."""
        while True:
            try:
                return future.result(timeout=max(1.0, state["next_report"] - time.time()))
            except FutureTimeout:
                if time.time() >= state["next_report"]:
                    report()
                    state["next_report"] = time.time() + report_every

    if n_done < n_batches:
        # one BLAS / OpenMP thread per worker: the parallelism is over the batches
        with threadpool_limits(limits=1), ThreadPoolExecutor(workers, initializer=_worker_init) as pool:
            print(f"  local softness: {n_win} windows in {n_batches} batches of up to {chunk}, {workers} threads; "
                  f"threads of the numeric libraries: {_threads_text()}", flush=True)
            ms, busy = _speed_check(workers, K)
            print(f"  local softness: speed check: one {K} x {K} eigendecomposition takes {ms:.1f} ms with {workers} "
                  f"threads at once (busy cores: {busy:.1f}) -> the run takes about "
                  f"{_hms((n_batches - n_done) * chunk * T * ms / 1000.0 / workers)} on this machine", flush=True)
            try:
                for first in range(n_done, n_batches, workers):     # one round per set of workers
                    group = range(first, min(first + workers, n_batches))
                    futures = [pool.submit(batch_softness, b) for b in group]
                    for b, future in zip(group, futures):
                        s_w = wait_for(future)
                        w = windows[starts[b]:starts[b] + chunk].ravel()
                        for t in range(T):
                            sums[t] += np.bincount(w, weights=s_w[t].ravel(), minlength=N)
                        n_done = b + 1
                    if checkpoint is not None and time.time() - state["last_checkpoint"] >= checkpoint_every:
                        _save_checkpoint(checkpoint, sums, n_done, sig)
                        state["last_checkpoint"] = time.time()
            finally:
                stop.set()                                          # Ctrl-C or an error: the running batches stop at once
        if checkpoint is not None:
            _save_checkpoint(checkpoint, sums, n_done, sig)
        print(f"  local softness: finished in {_hms(time.time() - t_start)}", flush=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        softness_series = np.where(n_windows > 0, sums / np.maximum(n_windows, 1), np.nan)
    return softness_series, n_windows
