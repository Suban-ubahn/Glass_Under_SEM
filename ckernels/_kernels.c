/* =============================================================
 * ckernels/_kernels.c -- C versions of the slowest per-frame loops
 *
 *   neighbors     periodic neighbour search in an orthogonal box (cell list)
 *   defect_edges  edges between defect atoms closer than their pair cutoff
 *   add_spheres   occupancy field: one sphere of voxels added around every atom
 *   d2min         D^2_min (Falk & Langer) of every atom for one frame
 *   em_two_gaussians  EM iterations of a two-Gaussian mixture per item (TLS bimodality test)
 *
 * Called only through the wrappers in ckernels/__init__.py, which prepare
 * contiguous arrays of the stated types. Built by  pip install -e .  (setup.py).
 * Plain CPython buffer protocol: no NumPy headers needed.
 * ============================================================= */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int check_size(const Py_buffer *b, Py_ssize_t expected, const char *name)
{
    if (b->len != expected) {
        PyErr_Format(PyExc_ValueError, "%s has %zd bytes, expected %zd", name, b->len, expected);
        return 0;
    }
    return 1;
}

/* -------------------------------------------------------------
 * Growable list of (i, j, shift)
 * ------------------------------------------------------------- */
typedef struct {
    int64_t *i, *j, *s;
    size_t n, cap;
} PairList;

static int pairs_push(PairList *p, int64_t i, int64_t j, const int64_t s[3])
{
    if (p->n == p->cap) {
        size_t cap = p->cap ? 2 * p->cap : 1024;
        int64_t *ni = realloc(p->i, cap * sizeof *ni);
        if (!ni) return 0;
        p->i = ni;
        int64_t *nj = realloc(p->j, cap * sizeof *nj);
        if (!nj) return 0;
        p->j = nj;
        int64_t *ns = realloc(p->s, 3 * cap * sizeof *ns);
        if (!ns) return 0;
        p->s = ns;
        p->cap = cap;
    }
    p->i[p->n] = i;
    p->j[p->n] = j;
    memcpy(p->s + 3 * p->n, s, 3 * sizeof *s);
    p->n++;
    return 1;
}

/* -------------------------------------------------------------
 * neighbors(pos, box, species, cutoff, n_species) -> (i, j, S) as bytes (int64)
 *
 * Same pairs and shifts as ase.neighborlist.neighbor_list("ijS"): j is a
 * neighbour of i when |pos[j] - pos[i] + S * box| < cutoff[species_i, species_j].
 * Needs every box edge >= 3 * largest cutoff. Sorted by i.
 * ------------------------------------------------------------- */
static int find_pairs(Py_ssize_t n, const double *pos, const double *box, const int32_t *spec,
                      const double *cut, int ns, const int64_t nc[3], PairList *out)
{
    int64_t ncell = nc[0] * nc[1] * nc[2];
    double *wrapped = malloc((size_t)(3 * n + 1) * sizeof *wrapped);
    int64_t *offset = malloc((size_t)(3 * n + 1) * sizeof *offset);
    int64_t *cell = malloc((size_t)(3 * n + 1) * sizeof *cell);
    int64_t *start = calloc((size_t)ncell + 1, sizeof *start);
    int64_t *fill = malloc((size_t)ncell * sizeof *fill);
    int64_t *order = malloc((size_t)(n + 1) * sizeof *order);
    int ok = wrapped && offset && cell && start && fill && order;

    for (Py_ssize_t a = 0; ok && a < n; a++) {
        for (int d = 0; d < 3; d++) {
            double o = floor(pos[3 * a + d] / box[d]);
            double w = pos[3 * a + d] - o * box[d];
            if (w >= box[d]) { w -= box[d]; o += 1.0; }
            wrapped[3 * a + d] = w;
            offset[3 * a + d] = (int64_t)o;
            int64_t c = (int64_t)(w / box[d] * (double)nc[d]);
            if (c < 0) c = 0;
            if (c >= nc[d]) c = nc[d] - 1;
            cell[3 * a + d] = c;
        }
        start[(cell[3 * a] * nc[1] + cell[3 * a + 1]) * nc[2] + cell[3 * a + 2] + 1]++;
    }
    if (ok) {
        for (int64_t c = 0; c < ncell; c++) start[c + 1] += start[c];
        memcpy(fill, start, (size_t)ncell * sizeof *fill);
        for (Py_ssize_t a = 0; a < n; a++) {
            int64_t c = (cell[3 * a] * nc[1] + cell[3 * a + 1]) * nc[2] + cell[3 * a + 2];
            order[fill[c]++] = a;
        }
    }

    for (Py_ssize_t a = 0; ok && a < n; a++) {
        for (int dx = -1; ok && dx <= 1; dx++)
        for (int dy = -1; ok && dy <= 1; dy++)
        for (int dz = -1; ok && dz <= 1; dz++) {
            int delta[3] = {dx, dy, dz};
            int64_t c[3], image[3];
            for (int d = 0; d < 3; d++) {
                c[d] = cell[3 * a + d] + delta[d];
                image[d] = 0;
                if (c[d] < 0) { c[d] += nc[d]; image[d] = -1; }
                else if (c[d] >= nc[d]) { c[d] -= nc[d]; image[d] = 1; }
            }
            int64_t key = (c[0] * nc[1] + c[1]) * nc[2] + c[2];
            for (int64_t k = start[key]; k < start[key + 1]; k++) {
                int64_t b = order[k];
                int64_t shift[3];
                double r2 = 0.0;
                for (int d = 0; d < 3; d++) {
                    shift[d] = image[d] - offset[3 * b + d] + offset[3 * a + d];
                    double v = pos[3 * b + d] - pos[3 * a + d] + (double)shift[d] * box[d];
                    r2 += v * v;
                }
                if (!(sqrt(r2) < cut[(size_t)spec[a] * ns + spec[b]])) continue;
                if (b == a && !shift[0] && !shift[1] && !shift[2]) continue;
                if (!pairs_push(out, a, b, shift)) { ok = 0; break; }
            }
        }
    }

    free(wrapped); free(offset); free(cell); free(start); free(fill); free(order);
    return ok;
}

static PyObject *py_neighbors(PyObject *self, PyObject *args)
{
    Py_buffer pos, box, spec, cut;
    int ns;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*y*i", &pos, &box, &spec, &cut, &ns))
        return NULL;

    Py_ssize_t n = spec.len / (Py_ssize_t)sizeof(int32_t);
    if (!check_size(&pos, n * 3 * (Py_ssize_t)sizeof(double), "positions") ||
        !check_size(&box, 3 * (Py_ssize_t)sizeof(double), "box") ||
        !check_size(&cut, (Py_ssize_t)ns * ns * (Py_ssize_t)sizeof(double), "cutoff table"))
        goto done;

    const double *p = pos.buf, *L = box.buf, *rc = cut.buf;
    const int32_t *sp = spec.buf;
    double rmax = 0.0;
    for (int k = 0; k < ns * ns; k++) if (rc[k] > rmax) rmax = rc[k];
    for (Py_ssize_t a = 0; a < n; a++) {
        if (sp[a] < 0 || sp[a] >= ns || !isfinite(p[3 * a]) || !isfinite(p[3 * a + 1]) || !isfinite(p[3 * a + 2])) {
            PyErr_SetString(PyExc_ValueError, "non-finite position or species index out of range");
            goto done;
        }
    }
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        if (!(rmax > 0.0) || !(L[d] >= 3.0 * rmax)) {
            PyErr_SetString(PyExc_ValueError, "box edges must be at least 3 times the largest cutoff (> 0)");
            goto done;
        }
        double cells = floor(L[d] / rmax);
        nc[d] = cells > 256.0 ? 256 : (int64_t)cells;     /* limits the memory of the cell table */
    }

    PairList pairs = {0};
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = find_pairs(n, p, L, sp, rc, ns, nc, &pairs);
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_NoMemory();
    } else {
        Py_ssize_t bytes = (Py_ssize_t)(pairs.n * sizeof(int64_t));
        result = Py_BuildValue("(NNN)",
                               PyByteArray_FromStringAndSize((const char *)pairs.i, bytes),
                               PyByteArray_FromStringAndSize((const char *)pairs.j, bytes),
                               PyByteArray_FromStringAndSize((const char *)pairs.s, 3 * bytes));
    }
    free(pairs.i); free(pairs.j); free(pairs.s);

done:
    PyBuffer_Release(&pos); PyBuffer_Release(&box); PyBuffer_Release(&spec); PyBuffer_Release(&cut);
    return result;
}

/* -------------------------------------------------------------
 * defect_edges(pos float32, species, cutoff float32, n_species) -> edges as bytes (int64 pairs a, b)
 *
 * All ordered pairs with 0 < |pos[a] - pos[b]| < cutoff[species_a, species_b], in
 * single precision and WITHOUT periodic images (as graph/defects.py defines the
 * defect subgraph), ordered by a, then b.
 * ------------------------------------------------------------- */
static PyObject *py_defect_edges(PyObject *self, PyObject *args)
{
    Py_buffer pos, spec, cut;
    int ns;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*i", &pos, &spec, &cut, &ns))
        return NULL;

    Py_ssize_t m = spec.len / (Py_ssize_t)sizeof(int32_t);
    if (!check_size(&pos, m * 3 * (Py_ssize_t)sizeof(float), "positions") ||
        !check_size(&cut, (Py_ssize_t)ns * ns * (Py_ssize_t)sizeof(float), "cutoff table"))
        goto done;

    const float *p = pos.buf, *rc = cut.buf;
    const int32_t *sp = spec.buf;
    for (Py_ssize_t a = 0; a < m; a++) {
        if (sp[a] < 0 || sp[a] >= ns) {
            PyErr_SetString(PyExc_ValueError, "species index out of range");
            goto done;
        }
    }

    int64_t *edges = NULL;
    size_t n = 0, cap = 0;
    int ok = 1;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t a = 0; ok && a < m; a++) {
        const float *row = rc + (size_t)sp[a] * ns;
        for (Py_ssize_t b = 0; b < m; b++) {
            float dx = p[3 * a] - p[3 * b];
            float dy = p[3 * a + 1] - p[3 * b + 1];
            float dz = p[3 * a + 2] - p[3 * b + 2];
            float r = sqrtf(dx * dx + dy * dy + dz * dz);
            if (r < row[sp[b]] && r > 0.0f) {
                if (n == cap) {
                    size_t newcap = cap ? 2 * cap : 1024;
                    int64_t *e = realloc(edges, 2 * newcap * sizeof *e);
                    if (!e) { ok = 0; break; }
                    edges = e;
                    cap = newcap;
                }
                edges[2 * n] = a;
                edges[2 * n + 1] = b;
                n++;
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!ok)
        PyErr_NoMemory();
    else
        result = PyByteArray_FromStringAndSize((const char *)edges, (Py_ssize_t)(2 * n * sizeof *edges));
    free(edges);

done:
    PyBuffer_Release(&pos); PyBuffer_Release(&spec); PyBuffer_Release(&cut);
    return result;
}

/* -------------------------------------------------------------
 * add_spheres(grid float32 [nx, ny, nz], voxels int64 [n, 3], offsets int64 [k, 3], nx, ny, nz)
 *
 * grid[(voxel + offset) mod shape] += 1 for every atom voxel and every offset:
 * the periodic convolution of the atom grid with a binary sphere kernel, done
 * directly (exact integers).
 * ------------------------------------------------------------- */
static inline int64_t wrap_index(int64_t v, int64_t n)
{
    if (v >= 0 && v < n) return v;
    v %= n;
    return v < 0 ? v + n : v;
}

static PyObject *py_add_spheres(PyObject *self, PyObject *args)
{
    Py_buffer grid, vox, off;
    Py_ssize_t nx, ny, nz;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "w*y*y*nnn", &grid, &vox, &off, &nx, &ny, &nz))
        return NULL;

    Py_ssize_t n = vox.len / (Py_ssize_t)(3 * sizeof(int64_t));
    Py_ssize_t k = off.len / (Py_ssize_t)(3 * sizeof(int64_t));
    if (nx <= 0 || ny <= 0 || nz <= 0) {
        PyErr_SetString(PyExc_ValueError, "empty grid");
        goto done;
    }
    if (!check_size(&grid, nx * ny * nz * (Py_ssize_t)sizeof(float), "grid") ||
        !check_size(&vox, n * 3 * (Py_ssize_t)sizeof(int64_t), "voxels") ||
        !check_size(&off, k * 3 * (Py_ssize_t)sizeof(int64_t), "offsets"))
        goto done;

    float *g = grid.buf;
    const int64_t *v = vox.buf, *o = off.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t a = 0; a < n; a++) {
        for (Py_ssize_t q = 0; q < k; q++) {
            int64_t x = wrap_index(v[3 * a] + o[3 * q], nx);
            int64_t y = wrap_index(v[3 * a + 1] + o[3 * q + 1], ny);
            int64_t z = wrap_index(v[3 * a + 2] + o[3 * q + 2], nz);
            g[(x * ny + y) * nz + z] += 1.0f;
        }
    }
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);

done:
    PyBuffer_Release(&grid); PyBuffer_Release(&vox); PyBuffer_Release(&off);
    return result;
}

/* -------------------------------------------------------------
 * d2min(pos, box, bounds, j, r0, min_neighbors, d2min_out, F_out)
 *
 * Neighbours of atom a: entries bounds[a] .. bounds[a+1] of j (neighbour index)
 * and r0 (bond vector in the reference). For the frame pos (minimum-image bond
 * vectors r1):  F = X Y^-1,  X = sum r1 r0^T,  Y = sum r0 r0^T,
 * D^2_min = sum |r1 - F r0|^2.  Atoms with too few neighbours or a singular Y
 * are left untouched in the output arrays (the caller fills them with NaN).
 * ------------------------------------------------------------- */

/* inverse of a 3x3 matrix by LU decomposition with partial pivoting (as LAPACK
 * getrf/getri, used by numpy.linalg.inv); returns 0 if a pivot is exactly zero */
static int invert3(const double A[9], double inv[9])
{
    double M[3][6];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 6; c++)
            M[r][c] = c < 3 ? A[3 * r + c] : (c - 3 == r ? 1.0 : 0.0);
    for (int col = 0; col < 3; col++) {
        int piv = col;
        for (int r = col + 1; r < 3; r++)
            if (fabs(M[r][col]) > fabs(M[piv][col])) piv = r;
        if (M[piv][col] == 0.0) return 0;
        if (piv != col)
            for (int c = 0; c < 6; c++) { double t = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = t; }
        for (int r = col + 1; r < 3; r++) {
            double f = M[r][col] / M[col][col];
            for (int c = col; c < 6; c++) M[r][c] -= f * M[col][c];
        }
    }
    for (int c = 0; c < 3; c++) {                       /* back substitution */
        for (int r = 2; r >= 0; r--) {
            double s = M[r][3 + c];
            for (int k = r + 1; k < 3; k++) s -= M[r][k] * inv[3 * k + c];
            inv[3 * r + c] = s / M[r][r];
        }
    }
    return 1;
}

static PyObject *py_d2min(PyObject *self, PyObject *args)
{
    Py_buffer pos, box, bounds, jb, r0b, out, Fout;
    Py_ssize_t min_nb;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*nw*w*", &pos, &box, &bounds, &jb, &r0b, &min_nb, &out, &Fout))
        return NULL;

    Py_ssize_t n = out.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t nb = jb.len / (Py_ssize_t)sizeof(int64_t);
    if (!check_size(&pos, n * 3 * (Py_ssize_t)sizeof(double), "positions") ||
        !check_size(&box, 3 * (Py_ssize_t)sizeof(double), "box") ||
        !check_size(&bounds, (n + 1) * (Py_ssize_t)sizeof(int64_t), "bounds") ||
        !check_size(&r0b, nb * 3 * (Py_ssize_t)sizeof(double), "reference bonds") ||
        !check_size(&Fout, n * 9 * (Py_ssize_t)sizeof(double), "F"))
        goto done;

    const double *p = pos.buf, *L = box.buf, *r0 = r0b.buf;
    const int64_t *bd = bounds.buf, *j = jb.buf;
    double *d2 = out.buf, *F = Fout.buf;
    for (Py_ssize_t a = 0; a < n; a++) {
        if (bd[a] < 0 || bd[a + 1] < bd[a] || bd[a + 1] > nb) {
            PyErr_SetString(PyExc_ValueError, "invalid neighbour bounds");
            goto done;
        }
    }
    for (Py_ssize_t k = 0; k < nb; k++) {
        if (j[k] < 0 || j[k] >= n) {
            PyErr_SetString(PyExc_ValueError, "neighbour index out of range");
            goto done;
        }
    }

    int ok = 1;
    Py_BEGIN_ALLOW_THREADS
    int64_t largest = 0;
    for (Py_ssize_t a = 0; a < n; a++)
        if (bd[a + 1] - bd[a] > largest) largest = bd[a + 1] - bd[a];
    double *r1 = malloc((size_t)(3 * largest + 1) * sizeof *r1);
    ok = r1 != NULL;
    for (Py_ssize_t a = 0; ok && a < n; a++) {
        int64_t first = bd[a], count = bd[a + 1] - bd[a];
        if (count < min_nb) continue;
        double X[9] = {0}, Y[9] = {0}, Yi[9], Fa[9];
        for (int64_t k = 0; k < count; k++) {
            const double *b0 = r0 + 3 * (first + k);
            double *b1 = r1 + 3 * k;
            for (int d = 0; d < 3; d++) {
                double raw = p[3 * j[first + k] + d] - p[3 * a + d];
                b1[d] = raw - L[d] * rint(raw / L[d]);
            }
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    X[3 * r + c] += b1[r] * b0[c];
                    Y[3 * r + c] += b0[r] * b0[c];
                }
        }
        if (!invert3(Y, Yi)) continue;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Fa[3 * r + c] = X[3 * r] * Yi[c] + X[3 * r + 1] * Yi[3 + c] + X[3 * r + 2] * Yi[6 + c];
        double sum = 0.0;
        for (int64_t k = 0; k < count; k++) {
            const double *b0 = r0 + 3 * (first + k);
            for (int r = 0; r < 3; r++) {
                double e = r1[3 * k + r] - (b0[0] * Fa[3 * r] + b0[1] * Fa[3 * r + 1] + b0[2] * Fa[3 * r + 2]);
                sum += e * e;
            }
        }
        d2[a] = sum;
        memcpy(F + 9 * a, Fa, sizeof Fa);
    }
    free(r1);
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_NoMemory();
        goto done;
    }
    result = Py_None;
    Py_INCREF(result);

done:
    PyBuffer_Release(&pos); PyBuffer_Release(&box); PyBuffer_Release(&bounds); PyBuffer_Release(&jb);
    PyBuffer_Release(&r0b); PyBuffer_Release(&out); PyBuffer_Release(&Fout);
    return result;
}

/* -------------------------------------------------------------
 * em_two_gaussians(X, means, sigmas, weights, sigma_floor, loglik, labels, T, D, n_iter)
 *
 * M independent items, each with T samples of dimension D (X [M, T, D]).
 * For every item n_iter EM iterations of a mixture of two isotropic Gaussians,
 * started from means [M, 2, D], sigmas [M, 2] and weights [M, 2] (all three are
 * updated in place); a sigma never falls below sigma_floor [M]. Written: the
 * log-likelihood of the last E step (loglik [M]) and the component with the
 * larger responsibility in that step (labels int64 [M, T], 0 on a tie). With
 * n_iter = 0 the caller's loglik is left as it is and all labels are 0.
 * ------------------------------------------------------------- */
static void em_item(const double *x, Py_ssize_t T, Py_ssize_t D, Py_ssize_t n_iter, double sigma_floor,
                    double *mean, double *sigma, double *weight, double *resp,
                    double *loglik, int64_t *labels)
{
    const double two_pi = 2.0 * 3.14159265358979323846;
    for (Py_ssize_t t = 0; t < 2 * T; t++) resp[t] = 0.0;
    for (Py_ssize_t it = 0; it < n_iter; it++) {
        double s2[2], c[2], total[2] = {0.0, 0.0}, ll = 0.0;
        for (int k = 0; k < 2; k++) {
            s2[k] = sigma[k] * sigma[k] + 1e-300;
            c[k] = log(weight[k] + 1e-300) - 0.5 * (double)D * log(two_pi * s2[k]);
        }
        for (Py_ssize_t t = 0; t < T; t++) {                    /* E step */
            double lr[2];
            for (int k = 0; k < 2; k++) {
                double sq = 0.0;
                for (Py_ssize_t d = 0; d < D; d++) {
                    double e = x[t * D + d] - mean[k * D + d];
                    sq += e * e;
                }
                lr[k] = c[k] - 0.5 * sq / s2[k];
            }
            int hi = lr[1] > lr[0];
            double other = exp(lr[1 - hi] - lr[hi]);            /* relative to the larger one */
            double sum = 1.0 + other;
            ll += lr[hi] + log(sum + 1e-300);
            resp[2 * t + hi] = 1.0 / sum;
            resp[2 * t + 1 - hi] = other / sum;
            total[0] += resp[2 * t];
            total[1] += resp[2 * t + 1];
        }
        *loglik = ll;
        for (int k = 0; k < 2; k++) {                           /* M step */
            double Nk = total[k] + 1e-12;
            double *mu = mean + k * D;
            for (Py_ssize_t d = 0; d < D; d++) {
                double sum = 0.0;
                for (Py_ssize_t t = 0; t < T; t++) sum += resp[2 * t + k] * x[t * D + d];
                mu[d] = sum / Nk;
            }
            double var = 0.0;
            for (Py_ssize_t t = 0; t < T; t++) {
                double sq = 0.0;
                for (Py_ssize_t d = 0; d < D; d++) {
                    double e = x[t * D + d] - mu[d];
                    sq += e * e;
                }
                var += resp[2 * t + k] * sq;
            }
            var /= Nk * (double)D;
            double least = sigma_floor * sigma_floor;
            sigma[k] = sqrt(var > least || isnan(var) ? var : least);
            weight[k] = Nk / (double)T;
        }
    }
    for (Py_ssize_t t = 0; t < T; t++) labels[t] = resp[2 * t + 1] > resp[2 * t];
}

static PyObject *py_em_two_gaussians(PyObject *self, PyObject *args)
{
    Py_buffer x, mean, sigma, weight, least, loglik, labels;
    Py_ssize_t T, D, n_iter;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "y*w*w*w*y*w*w*nnn", &x, &mean, &sigma, &weight, &least, &loglik, &labels,
                          &T, &D, &n_iter))
        return NULL;

    Py_ssize_t m = loglik.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t size = (Py_ssize_t)sizeof(double);
    if (T < 0 || D < 0) {
        PyErr_SetString(PyExc_ValueError, "negative dimension");
        goto done;
    }
    if (!check_size(&x, m * T * D * size, "samples") ||
        !check_size(&mean, m * 2 * D * size, "means") ||
        !check_size(&sigma, m * 2 * size, "sigmas") ||
        !check_size(&weight, m * 2 * size, "weights") ||
        !check_size(&least, m * size, "sigma floor") ||
        !check_size(&loglik, m * size, "loglik") ||
        !check_size(&labels, m * T * (Py_ssize_t)sizeof(int64_t), "labels"))
        goto done;

    int ok;
    Py_BEGIN_ALLOW_THREADS
    double *resp = malloc((size_t)(2 * T + 1) * sizeof *resp);
    ok = resp != NULL;
    for (Py_ssize_t a = 0; ok && a < m; a++)
        em_item((const double *)x.buf + a * T * D, T, D, n_iter, ((const double *)least.buf)[a],
                (double *)mean.buf + a * 2 * D, (double *)sigma.buf + a * 2, (double *)weight.buf + a * 2,
                resp, (double *)loglik.buf + a, (int64_t *)labels.buf + a * T);
    free(resp);
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_NoMemory();
        goto done;
    }
    result = Py_None;
    Py_INCREF(result);

done:
    PyBuffer_Release(&x); PyBuffer_Release(&mean); PyBuffer_Release(&sigma); PyBuffer_Release(&weight);
    PyBuffer_Release(&least); PyBuffer_Release(&loglik); PyBuffer_Release(&labels);
    return result;
}

/* ------------------------------------------------------------- */

static PyMethodDef methods[] = {
    {"neighbors", py_neighbors, METH_VARARGS, "Periodic neighbour search (orthogonal box)."},
    {"defect_edges", py_defect_edges, METH_VARARGS, "Edges between defect atoms."},
    {"add_spheres", py_add_spheres, METH_VARARGS, "Add a sphere of voxels around every atom."},
    {"d2min", py_d2min, METH_VARARGS, "D^2_min of every atom for one frame."},
    {"em_two_gaussians", py_em_two_gaussians, METH_VARARGS, "EM of a two-Gaussian mixture per item."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_kernels", "C kernels of Glass_Under_SEM.", -1, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__kernels(void)
{
    return PyModule_Create(&module);
}
