#pragma once
#include <stddef.h>
#include <stdint.h>

void audio_init(void);
/* Blocks until `n` samples are read. Returns samples actually read. */
size_t audio_read(int16_t *out, size_t n);
