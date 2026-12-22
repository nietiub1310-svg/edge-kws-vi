#pragma once

/* Starts WiFi and MQTT in the background; both reconnect on their own. */
void net_start(void);
/* Safe to call from any task; dropped if MQTT is not connected. */
void net_publish_detection(const char *keyword, float score);
