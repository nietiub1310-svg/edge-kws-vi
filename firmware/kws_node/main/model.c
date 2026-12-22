/* PLACEHOLDER: "detects" loud sound (clap) so the whole pipeline can be tested
 * before the real int8 model exists. Week 4-5 replaces this with TFLite Micro. */
#include "model.h"

float model_infer(const feature_frame_t *frames)
{
    float max = -100.0f;
    for (int f = N_FRAMES - 10; f < N_FRAMES; f++) {
        if (frames[f].mel[0] > max) {
            max = frames[f].mel[0];
        }
    }
    /* log energy: about -9 quiet room, about -3 clap near the mic */
    float score = (max + 7.0f) / 4.0f;
    if (score < 0.0f) score = 0.0f;
    if (score > 1.0f) score = 1.0f;
    return score;
}
