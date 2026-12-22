#include "net.h"

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "mqtt_client.h"

static const char *TAG = "net";
static esp_mqtt_client_handle_t s_mqtt;
static atomic_bool s_mqtt_ready;
static bool s_mqtt_started;

static void mqtt_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (id == MQTT_EVENT_CONNECTED) {
        ESP_LOGI(TAG, "MQTT connected");
        s_mqtt_ready = true;
    } else if (id == MQTT_EVENT_DISCONNECTED) {
        ESP_LOGW(TAG, "MQTT disconnected");
        s_mqtt_ready = false;
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "WiFi lost, reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        ESP_LOGI(TAG, "got IP " IPSTR, IP2STR(&e->ip_info.ip));
        if (!s_mqtt_started) {
            s_mqtt_started = true;
            ESP_ERROR_CHECK(esp_mqtt_client_start(s_mqtt));
        }
    }
}

void net_start(void)
{
    const esp_mqtt_client_config_t mqtt_cfg = {
        .broker.address.uri = CONFIG_APP_BROKER_URI,
        .credentials.client_id = "kws-node",
        .session.keepalive = 30,
    };
    s_mqtt = esp_mqtt_client_init(&mqtt_cfg);
    ESP_ERROR_CHECK(esp_mqtt_client_register_event(s_mqtt, ESP_EVENT_ANY_ID, mqtt_event_handler, NULL));

    ESP_ERROR_CHECK(esp_netif_init());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL));

    wifi_config_t cfg = {0};
    strlcpy((char *)cfg.sta.ssid, CONFIG_APP_WIFI_SSID, sizeof(cfg.sta.ssid));
    strlcpy((char *)cfg.sta.password, CONFIG_APP_WIFI_PASSWORD, sizeof(cfg.sta.password));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

void net_publish_detection(const char *keyword, float score)
{
    if (!s_mqtt_ready) {
        ESP_LOGW(TAG, "MQTT not ready, detection dropped");
        return;
    }
    char json[96];
    snprintf(json, sizeof(json), "{\"keyword\":\"%s\",\"score\":%.2f,\"ts_ms\":%lld}", keyword, score,
             (long long)(esp_timer_get_time() / 1000));
    /* enqueue: returns immediately, the MQTT task does the network I/O */
    esp_mqtt_client_enqueue(s_mqtt, "home/kws/event", json, 0, 0, 0, true);

    if (strlen(CONFIG_APP_TARGET_DEVICE) > 0) {
        esp_mqtt_client_enqueue(s_mqtt, "home/device/" CONFIG_APP_TARGET_DEVICE "/set", "TOGGLE", 0, 1, 0, true);
    }
}
