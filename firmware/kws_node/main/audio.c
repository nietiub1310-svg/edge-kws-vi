/* INMP441 over I2S: 24-bit data left-aligned in a 32-bit slot, L/R pin to GND = left channel. */
#include "audio.h"

#include "app_config.h"
#include "driver/i2s_std.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

static i2s_chan_handle_t s_rx;

void audio_init(void)
{
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan.dma_desc_num = 6;
    chan.dma_frame_num = HOP_SAMPLES;
    ESP_ERROR_CHECK(i2s_new_channel(&chan, NULL, &s_rx));

    i2s_std_config_t cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = CONFIG_APP_I2S_BCLK_GPIO,
            .ws = CONFIG_APP_I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din = CONFIG_APP_I2S_DIN_GPIO,
        },
    };
    cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx, &cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx));
}

size_t audio_read(int16_t *out, size_t n)
{
    static int32_t raw[HOP_SAMPLES];
    size_t done = 0;

    while (done < n) {
        size_t want = n - done;
        if (want > HOP_SAMPLES) {
            want = HOP_SAMPLES;
        }
        size_t got_bytes = 0;
        if (i2s_channel_read(s_rx, raw, want * sizeof(int32_t), &got_bytes, portMAX_DELAY) != ESP_OK) {
            break;
        }
        size_t got = got_bytes / sizeof(int32_t);
        for (size_t i = 0; i < got; i++) {
            /* >>14 instead of >>16: x4 digital gain, INMP441 is quiet */
            int32_t s = raw[i] >> 14;
            if (s > INT16_MAX) s = INT16_MAX;
            if (s < INT16_MIN) s = INT16_MIN;
            out[done + i] = (int16_t)s;
        }
        done += got;
    }
    return done;
}
