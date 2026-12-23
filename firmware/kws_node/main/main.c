/*
 * kws_node - ESP32
 *
 *   audio_task --(stream buffer: samples)--> feature_task --(queue: frames)--> infer_task --> MQTT
 *
 * Core 0: WiFi/MQTT (ESP-IDF default). Core 1: the three tasks below.
 * Priority: audio > feature > infer, so slow inference never makes us lose samples.
 */
#include <string.h>

#include "app_config.h"
#include "audio.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "log_mel.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"
#include "model.h"
#include "net.h"
#include "nvs_flash.h"

static const char *TAG = "kws";

static StreamBufferHandle_t s_samples; /* int16 samples, audio -> feature */
static QueueHandle_t s_frames;         /* feature_frame_t, feature -> infer */

static void audio_task(void *arg)
{
    static int16_t hop[HOP_SAMPLES];
    uint32_t dropped = 0;

    while (true) {
        size_t n = audio_read(hop, HOP_SAMPLES);
        size_t bytes = n * sizeof(int16_t);
        /* timeout 0: never block the microphone, count drops instead.
         * All-or-nothing, so the byte stream stays aligned to whole samples. */
        if (xStreamBufferSpacesAvailable(s_samples) < bytes) {
            if (++dropped % 50 == 1) {
                ESP_LOGW(TAG, "audio buffer full, dropped %lu hops", (unsigned long)dropped);
            }
            continue;
        }
        xStreamBufferSend(s_samples, hop, bytes, 0);
    }
}

static void feature_task(void *arg)
{
    static int16_t window[WINDOW_SAMPLES];
    const size_t keep = WINDOW_SAMPLES - HOP_SAMPLES;
    feature_frame_t frame;

    while (true) {
        /* slide the window: keep the last 10 ms, read 20 ms of new samples */
        memmove(window, window + HOP_SAMPLES, keep * sizeof(int16_t));
        uint8_t *dst = (uint8_t *)(window + keep);
        size_t need = HOP_SAMPLES * sizeof(int16_t);
        while (need > 0) {
            size_t got = xStreamBufferReceive(s_samples, dst, need, portMAX_DELAY);
            dst += got;
            need -= got;
        }
        features_compute(window, &frame);
        xQueueSend(s_frames, &frame, portMAX_DELAY);
    }
}

static void infer_task(void *arg)
{
    static feature_frame_t frames[N_FRAMES]; /* sliding ~1 s, oldest first */
    float scores[SMOOTH_COUNT] = {0};
    int score_idx = 0, seen = 0;
    int64_t last_detect_us = -(int64_t)REFRACTORY_MS * 1000;

    while (true) {
        memmove(frames, frames + 1, (N_FRAMES - 1) * sizeof(feature_frame_t));
        xQueueReceive(s_frames, &frames[N_FRAMES - 1], portMAX_DELAY);
        if (++seen < N_FRAMES || seen % INFER_EVERY_FRAMES != 0) {
            continue;
        }

        int64_t t0 = esp_timer_get_time();
        scores[score_idx] = model_infer(frames);
        score_idx = (score_idx + 1) % SMOOTH_COUNT;
        int64_t infer_us = esp_timer_get_time() - t0;

        float avg = 0;
        for (int i = 0; i < SMOOTH_COUNT; i++) {
            avg += scores[i] / SMOOTH_COUNT;
        }

        int64_t now = esp_timer_get_time();
        bool refractory = (now - last_detect_us) < (int64_t)REFRACTORY_MS * 1000;
        if (avg * 100 >= CONFIG_APP_SCORE_THRESHOLD_PCT && !refractory) {
            last_detect_us = now;
            ESP_LOGI(TAG, "DETECTED score=%.2f infer=%lld us", avg, (long long)infer_us);
            net_publish_detection("hey_nova", avg);
        }
    }
}

void app_main(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    s_samples = xStreamBufferCreate(8 * HOP_SAMPLES * sizeof(int16_t), HOP_SAMPLES * sizeof(int16_t));
    s_frames = xQueueCreate(8, sizeof(feature_frame_t));
    configASSERT(s_samples && s_frames);

    features_init();
    net_start(); /* detection works even if WiFi is down */
    audio_init();

    TaskHandle_t h_audio, h_feature, h_infer;
    xTaskCreatePinnedToCore(audio_task, "audio", 4096, NULL, 7, &h_audio, 1);
    xTaskCreatePinnedToCore(feature_task, "feature", 4096, NULL, 6, &h_feature, 1);
    xTaskCreatePinnedToCore(infer_task, "infer", 8192, NULL, 5, &h_infer, 1);

    /* Health log: the numbers we need for docs/benchmark.md */
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(10000));
        ESP_LOGI(TAG, "free heap=%lu min=%lu | stack left: audio=%u feature=%u infer=%u",
                 (unsigned long)esp_get_free_heap_size(), (unsigned long)esp_get_minimum_free_heap_size(),
                 (unsigned)uxTaskGetStackHighWaterMark(h_audio), (unsigned)uxTaskGetStackHighWaterMark(h_feature),
                 (unsigned)uxTaskGetStackHighWaterMark(h_infer));
    }
}
