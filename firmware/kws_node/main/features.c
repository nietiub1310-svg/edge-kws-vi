/* PLACEHOLDER: writes the log energy of the window into every bin.
 * Week 4 replaces this with real log-mel (window -> FFT -> mel filterbank -> log)
 * and a unit test that compares it with the Python pipeline. */
#include "features.h"

#include <math.h>

void features_compute(const int16_t *window, feature_frame_t *out)
{
    float energy = 0.0f;
    for (int i = 0; i < WINDOW_SAMPLES; i++) {
        float x = window[i] / 32768.0f;
        energy += x * x;
    }
    float log_e = logf(energy / WINDOW_SAMPLES + 1e-10f);
    for (int m = 0; m < N_MELS; m++) {
        out->mel[m] = log_e;
    }
}
