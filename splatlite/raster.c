// Differentiable Gaussian rasteriser. Each splat is an ellipse on the image with a colour and an
// opacity; pixels blend them front to back:
//
//     w_i = alpha_i * exp(-0.5 * d' A_i d)        d = pixel - centre, A = inverse 2D covariance
//     C   = sum_i T_i w_i c_i + T_end * bg        T_i = prod_{j<i} (1 - w_j)
//
// Backward pass, by hand. Let S_i be the colour seen just behind splat i (as if nothing were in
// front of it). Then dC/dw_i = T_i (c_i - S_i), and S is built walking back to front:
// S_{i-1} = w_i c_i + (1 - w_i) S_i, starting from S_n = bg. The rest is the chain rule through w.
//
// The image is cut into 16 x 16 tiles that run in parallel. Within a tile each splat is processed
// for all 256 pixels at once, which the compiler turns into SIMD.
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define TS 16
#define TP (TS * TS)

// exp(x) for x <= 0 to about 1e-7 relative: 2^k times a polynomial. Plain code, so it vectorises.
static inline float expn(float x) {
    float t = x * 1.44269504f, f = floorf(t), r = (t - f) * 0.69314718f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.041666667f + r * (0.0083333333f + r * 0.0013888889f)))));
    union { int32_t i; float f; } u; u.i = ((int32_t)f + 127) << 23;
    return p * u.f;
}

// n splats, already sorted near to far. m: centres (n,2) in pixels. A: (n,3) as xx, xy, yy.
// ext: (n,2) half sizes of the box to touch. col: (n,3). al: (n).
// out: H*W*3 image, trans: H*W leftover transmittance.
// If dout is given (dLoss/dImage), gradients are ADDED to gm (n,2), gA (n,3), gc (n,3), ga (n).
void splat(int n, const float *m, const float *A, const float *ext, const float *col, const float *al,
           int W, int H, const float *bg, float *out, float *trans,
           const float *dout, float *gm, float *gA, float *gc, float *ga, int threads) {
    int tw = (W + TS - 1) / TS, th = (H + TS - 1) / TS, nt = tw * th;
    int *cnt = calloc(nt + 1, sizeof(int)), *box = malloc(sizeof(int) * 4 * (n > 0 ? n : 1));
    for (int i = 0; i < n; i++) {
        float x0 = m[2*i] - ext[2*i], x1 = m[2*i] + ext[2*i], y0 = m[2*i+1] - ext[2*i+1], y1 = m[2*i+1] + ext[2*i+1];
        int *b = box + 4 * i;
        if (!(x1 > 0 && y1 > 0 && x0 < W && y0 < H)) { b[0] = 1; b[1] = 0; b[2] = 1; b[3] = 0; continue; }
        b[0] = (int)fmaxf(x0, 0) / TS; b[1] = (int)fminf(x1, W - 1) / TS; b[2] = (int)fmaxf(y0, 0) / TS; b[3] = (int)fminf(y1, H - 1) / TS;
        for (int y = b[2]; y <= b[3]; y++) for (int x = b[0]; x <= b[1]; x++) cnt[y * tw + x + 1]++;
    }
    int most = 0;
    for (int t = 0; t < nt; t++) { if (cnt[t + 1] > most) most = cnt[t + 1]; cnt[t + 1] += cnt[t]; }
    int *list = malloc(sizeof(int) * (cnt[nt] + 1)), *pos = malloc(sizeof(int) * nt);
    memcpy(pos, cnt, sizeof(int) * nt);
    for (int i = 0; i < n; i++) { int *b = box + 4 * i; for (int y = b[2]; y <= b[3]; y++) for (int x = b[0]; x <= b[1]; x++) list[pos[y * tw + x]++] = i; }

    #pragma omp parallel num_threads(threads)
    {
        int layers = dout ? most : 1;
        float *ws = aligned_alloc(64, sizeof(float) * TP * (layers + 1)), *ts = aligned_alloc(64, sizeof(float) * TP * (layers + 1));
        // Splats cross tiles, so each thread sums into its own copy.
        float *G = dout ? calloc((size_t)n * 9 + 1, sizeof(float)) : 0;
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < nt; t++) {
            int X = (t % tw) * TS, Y = (t / tw) * TS, k = 0, a = cnt[t], b = cnt[t + 1];
            float T[TP] __attribute__((aligned(64))), C[3][TP] __attribute__((aligned(64)));
            float px[TP] __attribute__((aligned(64))), py[TP] __attribute__((aligned(64)));
            for (int p = 0; p < TP; p++) { T[p] = 1; C[0][p] = C[1][p] = C[2][p] = 0; px[p] = X + p % TS + 0.5f; py[p] = Y + p / TS + 0.5f; }
            for (int q = a; q < b; q++) {
                int i = list[q]; float *w = dout ? ws + (size_t)TP * k : ws, *tt = dout ? ts + (size_t)TP * k : ts;
                float mx = m[2*i], my = m[2*i+1], xx = A[3*i], xy = A[3*i+1], yy = A[3*i+2], o = al[i], r = col[3*i], g = col[3*i+1], bl = col[3*i+2], left = 0;
                #pragma omp simd reduction(+ : left)
                for (int p = 0; p < TP; p++) {
                    float dx = px[p] - mx, dy = py[p] - my, e = xx * dx * dx + 2 * xy * dx * dy + yy * dy * dy;
                    float v = e < 9.f ? o * expn(-0.5f * fminf(e, 9.f)) : 0.f;      // cut at three sigma
                    w[p] = v; tt[p] = T[p];
                    float h = T[p] * v;
                    C[0][p] += h * r; C[1][p] += h * g; C[2][p] += h * bl;
                    T[p] *= 1 - v; left += T[p];
                }
                k++;
                if (left < 1e-4f * TP) break;                                      // nothing behind can be seen
            }
            for (int p = 0; p < TP; p++) {
                int x = X + p % TS, y = Y + p / TS;
                if (x >= W || y >= H) continue;
                float *o = out + 3 * ((size_t)y * W + x);
                for (int c = 0; c < 3; c++) o[c] = C[c][p] + T[p] * bg[c];
                if (trans) trans[(size_t)y * W + x] = T[p];
            }
            if (!dout) continue;
            float D[3][TP] __attribute__((aligned(64))), S[3][TP] __attribute__((aligned(64)));
            for (int p = 0; p < TP; p++) {
                int x = X + p % TS, y = Y + p / TS, in = x < W && y < H;
                for (int c = 0; c < 3; c++) { D[c][p] = in ? dout[3 * ((size_t)y * W + x) + c] : 0; S[c][p] = bg[c]; }
            }
            while (k-- > 0) {
                int i = list[a + k]; float *w = ws + (size_t)TP * k, *tt = ts + (size_t)TP * k, *q = G + (size_t)9 * i;
                float mx = m[2*i], my = m[2*i+1], xx = A[3*i], xy = A[3*i+1], yy = A[3*i+2], r = col[3*i], g = col[3*i+1], bl = col[3*i+2];
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0;
                #pragma omp simd reduction(+ : s0, s1, s2, s3, s4, s5, s6, s7, s8)
                for (int p = 0; p < TP; p++) {
                    float dx = px[p] - mx, dy = py[p] - my, h = tt[p] * w[p];
                    float dw = tt[p] * (D[0][p] * (r - S[0][p]) + D[1][p] * (g - S[1][p]) + D[2][p] * (bl - S[2][p])), u = dw * w[p];
                    s0 += u * (xx * dx + xy * dy); s1 += u * (xy * dx + yy * dy);      // dw/dcentre = w A d
                    s2 -= 0.5f * u * dx * dx; s3 -= u * dx * dy; s4 -= 0.5f * u * dy * dy; // dw/dA = -w/2 dd'
                    s5 += h * D[0][p]; s6 += h * D[1][p]; s7 += h * D[2][p]; s8 += u;
                    S[0][p] = w[p] * r + (1 - w[p]) * S[0][p]; S[1][p] = w[p] * g + (1 - w[p]) * S[1][p]; S[2][p] = w[p] * bl + (1 - w[p]) * S[2][p];
                }
                q[0] += s0; q[1] += s1; q[2] += s2; q[3] += s3; q[4] += s4; q[5] += s5; q[6] += s6; q[7] += s7; q[8] += s8;
            }
        }
        if (dout) {
            #pragma omp critical
            for (int i = 0; i < n; i++) {
                float *q = G + (size_t)9 * i;
                gm[2*i] += q[0]; gm[2*i+1] += q[1]; gA[3*i] += q[2]; gA[3*i+1] += q[3]; gA[3*i+2] += q[4];
                gc[3*i] += q[5]; gc[3*i+1] += q[6]; gc[3*i+2] += q[7]; ga[i] += q[8] / al[i];
            }
            free(G);
        }
        free(ws); free(ts);
    }
    free(cnt); free(box); free(list); free(pos);
}
