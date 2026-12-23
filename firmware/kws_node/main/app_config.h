#pragma once

/* Must match training/features.py exactly, otherwise the model sees different features. */
#define SAMPLE_RATE_HZ 16000
#define WINDOW_SAMPLES 480 /* 30 ms */
#define HOP_SAMPLES 320    /* 20 ms */
#define N_FFT 512          /* window zero-padded to a power of two */
#define N_MELS 40
#define F_MIN_HZ 20.0f
#define F_MAX_HZ 8000.0f
#define LOG_EPS 1e-6f
#define N_FRAMES 49 /* ~1 s of audio: 49 frames x 20 ms */

#define INFER_EVERY_FRAMES 5 /* run the model every 100 ms */
#define SMOOTH_COUNT 3       /* average the last 3 scores */
#define REFRACTORY_MS 1500   /* ignore new detections for 1.5 s */
