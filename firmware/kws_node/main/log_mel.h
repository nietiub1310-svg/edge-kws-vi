#pragma once
#include <stdint.h>

#include "app_config.h"

typedef struct {
    float mel[N_MELS];
} feature_frame_t;

/* Builds the lookup tables. Call once before features_compute(). */
void features_init(void);

/* window: WINDOW_SAMPLES samples -> one frame of N_MELS log-mel values.
 * Uses static buffers: call from one task only. */
void features_compute(const int16_t *window, feature_frame_t *out);
