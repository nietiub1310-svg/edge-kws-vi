/*
 * actuator_node - ESP32-C3
 *
 * MQTT contract (see docs/mqtt-topics.md):
 *   sub  home/device/<id>/set     "ON" | "OFF" | "TOGGLE"
 *   pub  home/device/<id>/state   "ON" | "OFF"            (retained)
 *   pub  home/device/<id>/status  "online" | "offline"    (retained, LWT)
 */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "mqtt_client.h"
#include "nvs_flash.h"

static const char *TAG = "actuator";

#define TOPIC_BASE "home/device/" CONFIG_APP_DEVICE_ID
#define TOPIC_SET TOPIC_BASE "/set"
#define TOPIC_STATE TOPIC_BASE "/state"
#define TOPIC_STATUS TOPIC_BASE "/status"

#define WIFI_CONNECTED_BIT BIT0

static EventGroupHandle_t s_wifi_events;
static esp_mqtt_client_handle_t s_mqtt;
static bool s_on = false;

/* ---------- Output (relay / LED) ---------- */

static void output_init(void)
{
    gpio_config_t io = {
        .pin_bit_mask = 1ULL << CONFIG_APP_RELAY_GPIO,
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&io));
}

static void output_apply(bool on)
{
    s_on = on;
#if CONFIG_APP_RELAY_ACTIVE_LOW
    gpio_set_level(CONFIG_APP_RELAY_GPIO, on ? 0 : 1);
#else
    gpio_set_level(CONFIG_APP_RELAY_GPIO, on ? 1 : 0);
#endif
    ESP_LOGI(TAG, "output -> %s", on ? "ON" : "OFF");
}

static void publish_state(void)
{
    esp_mqtt_client_publish(s_mqtt, TOPIC_STATE, s_on ? "ON" : "OFF", 0, 1, 1);
}

/* ---------- MQTT ---------- */

static void handle_command(const char *data, int len)
{
    if (len == 2 && strncmp(data, "ON", 2) == 0) {
        output_apply(true);
    } else if (len == 3 && strncmp(data, "OFF", 3) == 0) {
        output_apply(false);
    } else if (len == 6 && strncmp(data, "TOGGLE", 6) == 0) {
        output_apply(!s_on);
    } else {
        ESP_LOGW(TAG, "unknown command: %.*s", len, data);
        return;
    }
    publish_state();
}

static void mqtt_event_handler(void *arg, esp_event_base_t base, int32_t id, void *event_data)
{
    esp_mqtt_event_handle_t ev = event_data;

    switch ((esp_mqtt_event_id_t)id) {
    case MQTT_EVENT_CONNECTED:
        ESP_LOGI(TAG, "MQTT connected");
        esp_mqtt_client_subscribe(s_mqtt, TOPIC_SET, 1);
        esp_mqtt_client_publish(s_mqtt, TOPIC_STATUS, "online", 0, 1, 1);
        publish_state();
        break;
    case MQTT_EVENT_DISCONNECTED:
        ESP_LOGW(TAG, "MQTT disconnected (client will retry)");
        break;
    case MQTT_EVENT_DATA:
        /* topic and data are NOT null-terminated */
        if (ev->topic_len == (int)strlen(TOPIC_SET) &&
            strncmp(ev->topic, TOPIC_SET, ev->topic_len) == 0) {
            handle_command(ev->data, ev->data_len);
        }
        break;
    case MQTT_EVENT_ERROR:
        ESP_LOGE(TAG, "MQTT error");
        break;
    default:
        break;
    }
}

static void mqtt_start(void)
{
    const esp_mqtt_client_config_t cfg = {
        .broker.address.uri = CONFIG_APP_BROKER_URI,
        .credentials.client_id = "actuator-" CONFIG_APP_DEVICE_ID,
        .session.keepalive = 30,
        .session.last_will = {
            .topic = TOPIC_STATUS,
            .msg = "offline",
            .qos = 1,
            .retain = 1,
        },
    };
    s_mqtt = esp_mqtt_client_init(&cfg);
    ESP_ERROR_CHECK(esp_mqtt_client_register_event(s_mqtt, ESP_EVENT_ANY_ID, mqtt_event_handler, NULL));
    ESP_ERROR_CHECK(esp_mqtt_client_start(s_mqtt));
}

/* ---------- WiFi ---------- */

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "WiFi lost, reconnecting...");
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        ESP_LOGI(TAG, "got IP " IPSTR, IP2STR(&e->ip_info.ip));
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

static void wifi_start(void)
{
    s_wifi_events = xEventGroupCreate();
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

    xEventGroupWaitBits(s_wifi_events, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
}

/* ---------- Entry ---------- */

void app_main(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    output_init();
    output_apply(false);

    wifi_start();
    mqtt_start();
}
