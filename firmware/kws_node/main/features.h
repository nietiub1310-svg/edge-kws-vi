#pragma once
#include <stdint.h>

#include "app_config.h"

typedef struct {
    float mel[N_MELS];
} feature_frame_t;

/* window: WINDOW_SAMPLES samples -> one frame of N_MELS log-mel values */
void features_compute(const int16_t *window, feature_frame_t *out);
