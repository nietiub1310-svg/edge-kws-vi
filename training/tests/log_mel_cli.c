/* PC wrapper around the firmware's log_mel.c: int16 samples file in, float32 log-mel file out. */
#include <stdio.h>
#include <string.h>

#include "log_mel.h"

int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    if (!in || !out) return 1;

    int16_t window[WINDOW_SAMPLES];
    const size_t keep = WINDOW_SAMPLES - HOP_SAMPLES;
    feature_frame_t frame;
    features_init();
    size_t got = fread(window, sizeof(int16_t), WINDOW_SAMPLES, in);
    while (got == WINDOW_SAMPLES) {
        features_compute(window, &frame);
        fwrite(frame.mel, sizeof(float), N_MELS, out);
        memmove(window, window + HOP_SAMPLES, keep * sizeof(int16_t));
        got = keep + fread(window + keep, sizeof(int16_t), HOP_SAMPLES, in);
    }
    fclose(in);
    return fclose(out);
}
