/* A matrix of the transformer on its tiles: 8-bit inputs with a sign, the sums of tiles of 128 rows, 8-bit conversion of every sum, addition of the
   tiles; and the GELU by interpolation in a table. A sum runs over the rows in their order, one fused product after the other, so that it does not
   depend on the columns or inferences that are computed beside it. */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 128
#define LANE 16
#define WIDE 4                                            /* vectors of columns at a time */
#define SIDE 6                                            /* inferences at a time */
typedef float vec __attribute__((vector_size(4 * LANE), aligned(4), may_alias));

/* sums of `side` inferences (steps k, stride kr) for the WIDE * LANE columns of the panel p (rows x WIDE * LANE) */
static inline __attribute__((always_inline)) void block(const float *k, long kr, int rows, const float *p, int side, vec y[SIDE][WIDE])
{
    vec a[SIDE][WIDE];
    memset(a, 0, sizeof a);
    for (int i = 0; i < rows; i++, p += WIDE * LANE)
        for (int s = 0; s < side; s++)
            for (int w = 0; w < WIDE; w++)
                a[s][w] = k[s * kr + i] * ((const vec *)p)[w] + a[s][w];
    memcpy(y, a, sizeof a[0] * side);
}

/* outputs times scale. x: n inferences of `rows` inputs; a: full scale of the inputs; M: rows x ncol; q: step of the converters, tile x ncol.
   With code, the codes of the first tile are written there as well. */
void product(const float *x, long n, int rows, float a, const float *M, int ncol, const float *q, const float *scale, float *out, float *code)
{
    const int np = (ncol + WIDE * LANE - 1) / (WIDE * LANE), W = WIDE * LANE;
    float *k = malloc(sizeof(float) * n * rows), *p = calloc((size_t)rows * np * W, sizeof(float));
    for (long i = 0; i < n * rows; i++) {
        float v = x[i] / a;
        v = v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v;
        k[i] = rintf(v * 127.0f);
    }
    for (int b = 0; b < np; b++)                          /* panels of W columns, filled up with zeros */
        for (int i = 0; i < rows; i++)
            memcpy(p + ((long)b * rows + i) * W, M + (long)i * ncol + b * W, sizeof(float) * (ncol - b * W < W ? ncol - b * W : W));
    memset(out, 0, sizeof(float) * n * ncol);
    for (int r = 0; r < rows; r += ROWS) {
        const float *s = q + (long)(r / ROWS) * ncol;
        const int m = rows - r < ROWS ? rows - r : ROWS;
        for (int b = 0; b < np; b++) {
            const int c = ncol - b * W < W ? ncol - b * W : W;
            for (long i = 0; i < n; i += SIDE) {
                vec y[SIDE][WIDE];
                const int side = n - i < SIDE ? (int)(n - i) : SIDE;
                if (side == SIDE)
                    block(k + i * rows + r, rows, m, p + ((long)b * rows + r) * W, SIDE, y);
                else
                    for (int j = 0; j < side; j++)
                        block(k + (i + j) * rows + r, rows, m, p + ((long)b * rows + r) * W, 1, y + j);
                for (int j = 0; j < side; j++) {
                    const float *u = (const float *)y[j], *t = s + b * W;
                    float *o = out + (i + j) * ncol + b * W;
                    for (int l = 0; l < c; l++) {
                        float e = rintf(u[l] * (1.0f / 127.0f) / t[l]);
                        e = e < -128.0f ? -128.0f : e > 127.0f ? 127.0f : e;
                        o[l] += e * t[l];
                        if (code && !r)
                            code[(i + j) * ncol + b * W + l] = e;
                    }
                }
            }
        }
    }
    for (long i = 0; i < n; i++)
        for (int l = 0; l < ncol; l++)
            out[i * ncol + l] *= scale[l];
    free(k); free(p);
}

/* x Phi(x) in place, cubic interpolation in tab: value and slope times the step at -8, -8 + 1/64, .., 8; beyond, 0 and x */
void gelu(float *x, long n, const float *tab)
{
    for (long i = 0; i < n; i++) {
        const float v = x[i], u = (v < -8.0f ? -8.0f : v > 7.99f ? 7.99f : v) * 64.0f, f = floorf(u), t = u - f;
        const float *g = tab + 2 * ((int)f + 512);
        const float d = g[2] - g[0], y = g[0] + t * (g[1] + t * (3.0f * d - 2.0f * g[1] - g[3] + t * (g[1] + g[3] - 2.0f * d)));
        x[i] = v > 7.99f ? v : v < -8.0f ? 0.0f : y;
    }
}
