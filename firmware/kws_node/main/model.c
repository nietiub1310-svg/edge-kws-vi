/* PLACEHOLDER: "detects" loud sound (clap) so the whole pipeline can be tested
 * before the real int8 model exists. Week 4-5 replaces this with TFLite Micro. */
#include "model.h"

float model_infer(const feature_frame_t *frames)
{
    float max = -100.0f;
    for (int f = N_FRAMES - 10; f < N_FRAMES; f++) {
        float mean = 0.0f;
        for (int m = 0; m < N_MELS; m++) {
            mean += frames[f].mel[m] / N_MELS;
        }
        if (mean > max) {
            max = mean;
        }
    }
    /* rough guess, tune on hardware: about -3 quiet room, about +3 clap near the mic */
    float score = (max + 1.0f) / 4.0f;
    if (score < 0.0f) score = 0.0f;
    if (score > 1.0f) score = 1.0f;
    return score;
}
