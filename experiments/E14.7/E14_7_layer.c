/* One layer on its tiles: 8-bit inputs, the sums of tiles of 128 rows, 8-bit conversion of every sum, addition of the tiles.
   Images are stored as image, row, column, channel. A row of the matrix is one input of the filter: channel, then row and
   column of the filter window. */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 128
#define LANE 16
#define MAXC 4096
typedef float vec __attribute__((vector_size(4 * LANE), aligned(4), may_alias));

/* sums of a tile for all ncol columns at one output position; k[0..n-1], row[0..n-1]: the inputs that are not zero and their rows */
static void sums(const float *k, const int *row, int n, const float *M, int ncol, float *y)
{
    int j = 0;
    for (; j + 4 * LANE <= ncol; j += 4 * LANE) {
        vec a = {0}, b = {0}, c = {0}, d = {0}, e = {0}, f = {0}, g = {0}, h = {0};
        int i = 0;
        for (; i + 1 < n; i += 2) {                       /* two rows at a time */
            const vec *m = (const vec *)(M + (long)row[i] * ncol + j), *l = (const vec *)(M + (long)row[i + 1] * ncol + j);
            const float u = k[i], v = k[i + 1];
            a += u * m[0]; b += u * m[1]; c += u * m[2]; d += u * m[3];
            e += v * l[0]; f += v * l[1]; g += v * l[2]; h += v * l[3];
        }
        if (i < n) {
            const vec *m = (const vec *)(M + (long)row[i] * ncol + j);
            a += k[i] * m[0]; b += k[i] * m[1]; c += k[i] * m[2]; d += k[i] * m[3];
        }
        vec *o = (vec *)(y + j);
        o[0] = a + e; o[1] = b + f; o[2] = c + g; o[3] = d + h;
    }
    for (; j < ncol; j++) {
        float s = 0.0f;
        for (int i = 0; i < n; i++)
            s += k[i] * M[(long)row[i] * ncol + j];
        y[j] = s;
    }
}

/* inputs in steps of the converter at the input, with a border of zeros */
static float *steps(const float *x, int c, int h, int w, int pad, float a, int with_sign, int *H, int *W)
{
    *H = h + 2 * pad; *W = w + 2 * pad;
    float *k = calloc((size_t)*H * *W * c, sizeof(float));
    const float lo = with_sign ? -1.0f : 0.0f, n = with_sign ? 127.0f : 255.0f;
    for (int i = 0; i < h; i++) {
        const float *s = x + (long)i * w * c;
        float *d = k + ((long)(i + pad) * *W + pad) * c;
        for (int j = 0; j < w * c; j++) {
            float v = s[j] / a;
            v = v < lo ? lo : v > 1.0f ? 1.0f : v;
            d[j] = rintf(v * n);
        }
    }
    return k;
}

/* place of the input of every row from the first input of the filter window */
static int *places(int rows, int c, int W, int f)
{
    int *at = malloc(sizeof(int) * rows);
    for (int r = 0; r < rows; r++)
        at[r] = ((r / f % f) * W + r % f) * c + r / (f * f);
    return at;
}

/* inputs of n rows that are not zero */
static int gather(const float *p, const int *at, int n, float *v, int *row)
{
    int m = 0;
    for (int r = 0; r < n; r++) {
        const float u = p[at[r]];
        v[m] = u; row[m] = r;
        m += u != 0.0f;
    }
    return m;
}

/* outputs of a layer times scale plus offset. x: n images of h x w x c; M: rows x ncol, at most MAXC columns; q: step of the converters, tile x ncol */
void layer(const float *x, int n, int h, int w, int c, int f, int stride, int pad, float a, int with_sign, const float *M, int rows, int ncol,
           const float *q, const float *scale, const float *offset, float *out)
{
    const int ho = (h + 2 * pad - f) / stride + 1, wo = (w + 2 * pad - f) / stride + 1;
    const float unit = with_sign ? 1.0f / 127.0f : 1.0f / 255.0f;
    float y[MAXC], v[ROWS];
    int row[ROWS], H, W;
    for (int im = 0; im < n; im++) {
        float *k = steps(x + (long)im * h * w * c, c, h, w, pad, a, with_sign, &H, &W);
        int *at = places(rows, c, W, f);
        float *first = out + (long)im * ho * wo * ncol;
        memset(first, 0, sizeof(float) * ho * wo * ncol);
        for (int r = 0; r < rows; r += ROWS) {
            const float *s = q + (long)(r / ROWS) * ncol;
            for (int i = 0; i < ho; i++)
                for (int j = 0; j < wo; j++) {
                    float *o = first + ((long)i * wo + j) * ncol;
                    const int m = gather(k + ((long)i * stride * W + j * stride) * c, at + r, rows - r < ROWS ? rows - r : ROWS, v, row);
                    sums(v, row, m, M + (long)r * ncol, ncol, y);
                    for (int l = 0; l < ncol; l++) {
                        const float e = rintf(y[l] * unit / s[l]);
                        o[l] += (e < -128.0f ? -128.0f : e > 127.0f ? 127.0f : e) * s[l];
                    }
                }
        }
        for (int p = 0; p < ho * wo; p++, first += ncol)
            for (int l = 0; l < ncol; l++)
                first[l] = first[l] * scale[l] + offset[l];
        free(k); free(at);
    }
}

/* sums of one tile before conversion, for a matrix M of rows x ncol that starts at the row r0 of the layer */
void tile(const float *x, int n, int h, int w, int c, int f, int stride, int pad, float a, int with_sign, const float *M, int r0, int rows, int ncol, float *out)
{
    const int ho = (h + 2 * pad - f) / stride + 1, wo = (w + 2 * pad - f) / stride + 1;
    const float unit = with_sign ? 1.0f / 127.0f : 1.0f / 255.0f;
    float v[ROWS];
    int row[ROWS], H, W;
    for (int im = 0; im < n; im++) {
        float *k = steps(x + (long)im * h * w * c, c, h, w, pad, a, with_sign, &H, &W);
        int *at = places(r0 + rows, c, W, f);
        for (int i = 0; i < ho; i++)
            for (int j = 0; j < wo; j++) {
                const float *p = k + ((long)i * stride * W + j * stride) * c;
                float *o = out + (((long)im * ho + i) * wo + j) * ncol;
                sums(v, row, gather(p, at + r0, rows, v, row), M, ncol, o);
                for (int l = 0; l < ncol; l++)
                    o[l] *= unit;
            }
        free(k); free(at);
    }
}
