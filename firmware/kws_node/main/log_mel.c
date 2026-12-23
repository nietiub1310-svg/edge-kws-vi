/* Log-mel features: Hann window -> FFT -> power -> mel filters -> log.
 *
 * Plain C with no ESP-IDF calls, so the same file also compiles on the PC, where
 * training/tests/test_c_log_mel.py compares it with training/features.py.
 */
#include "log_mel.h"

#include <math.h>

#define N_BINS (N_FFT / 2 + 1)
#define PI_F 3.14159265358979f

static float s_hann[WINDOW_SAMPLES];
static float s_cos[N_FFT / 2], s_sin[N_FFT / 2];
static float s_re[N_FFT], s_im[N_FFT];

/* Mel filters are overlapping triangles, so each FFT bin feeds at most two of them:
 * bin k lies between edges s_seg[k] and s_seg[k] + 1, at relative position s_frac[k]. */
static int8_t s_seg[N_BINS]; /* -1: outside F_MIN..F_MAX */
static float s_frac[N_BINS];

static float hz_to_mel(float hz)
{
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

static float mel_to_hz(float mel)
{
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void features_init(void)
{
    for (int i = 0; i < WINDOW_SAMPLES; i++) {
        s_hann[i] = 0.5f - 0.5f * cosf(2.0f * PI_F * i / WINDOW_SAMPLES);
    }
    for (int i = 0; i < N_FFT / 2; i++) {
        s_cos[i] = cosf(2.0f * PI_F * i / N_FFT);
        s_sin[i] = sinf(2.0f * PI_F * i / N_FFT);
    }

    float edges[N_MELS + 2];
    const float mel_lo = hz_to_mel(F_MIN_HZ), mel_hi = hz_to_mel(F_MAX_HZ);
    for (int e = 0; e < N_MELS + 2; e++) {
        edges[e] = mel_to_hz(mel_lo + (mel_hi - mel_lo) * e / (N_MELS + 1));
    }
    for (int k = 0; k < N_BINS; k++) {
        float hz = (float)k * SAMPLE_RATE_HZ / N_FFT;
        s_seg[k] = -1;
        for (int e = 0; e < N_MELS + 1; e++) {
            if (hz >= edges[e] && hz < edges[e + 1]) {
                s_seg[k] = (int8_t)e;
                s_frac[k] = (hz - edges[e]) / (edges[e + 1] - edges[e]);
                break;
            }
        }
    }
}

/* In-place radix-2 FFT of s_re/s_im. */
static void fft(void)
{
    for (int i = 1, j = 0; i < N_FFT; i++) { /* bit-reversal reorder */
        int bit = N_FFT >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float t = s_re[i];
            s_re[i] = s_re[j];
            s_re[j] = t;
            t = s_im[i];
            s_im[i] = s_im[j];
            s_im[j] = t;
        }
    }
    for (int len = 2; len <= N_FFT; len <<= 1) {
        int half = len / 2, step = N_FFT / len;
        for (int start = 0; start < N_FFT; start += len) {
            for (int k = 0; k < half; k++) {
                float wr = s_cos[k * step], wi = -s_sin[k * step];
                int a = start + k, b = a + half;
                float tr = s_re[b] * wr - s_im[b] * wi;
                float ti = s_re[b] * wi + s_im[b] * wr;
                s_re[b] = s_re[a] - tr;
                s_im[b] = s_im[a] - ti;
                s_re[a] += tr;
                s_im[a] += ti;
            }
        }
    }
}

void features_compute(const int16_t *window, feature_frame_t *out)
{
    for (int i = 0; i < N_FFT; i++) {
        s_re[i] = i < WINDOW_SAMPLES ? window[i] / 32768.0f * s_hann[i] : 0.0f;
        s_im[i] = 0.0f;
    }
    fft();

    for (int m = 0; m < N_MELS; m++) {
        out->mel[m] = 0.0f;
    }
    for (int k = 0; k < N_BINS; k++) {
        int e = s_seg[k];
        if (e < 0) {
            continue;
        }
        float power = s_re[k] * s_re[k] + s_im[k] * s_im[k];
        if (e < N_MELS) {
            out->mel[e] += power * s_frac[k]; /* rising side of filter e */
        }
        if (e > 0) {
            out->mel[e - 1] += power * (1.0f - s_frac[k]); /* falling side of filter e-1 */
        }
    }
    for (int m = 0; m < N_MELS; m++) {
        out->mel[m] = logf(out->mel[m] + LOG_EPS);
    }
}
