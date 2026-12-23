#pragma once
#include "log_mel.h"

/* frames: N_FRAMES frames, oldest first. Returns wake word score in [0, 1]. */
float model_infer(const feature_frame_t *frames);
