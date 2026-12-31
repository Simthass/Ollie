# Waybar integration

Add the custom module to your Waybar modules list and configuration:

```json
"custom/ollie": {
    "exec": "/absolute/path/to/Ollie/.venv/bin/ollie status-bar",
    "return-type": "json",
    "interval": 4,
    "on-click": "/absolute/path/to/Ollie/.venv/bin/ollie desktop",
    "tooltip": true
}
```

Use your actual virtual environment path. Optionally style its state classes:

```css
#custom-ollie { padding: 0 10px; }
#custom-ollie.processing { color: #a5e3be; }
#custom-ollie.degraded, #custom-ollie.stale { color: #ffce80; }
#custom-ollie.muted { color: #9ca3af; }
#custom-ollie.error { color: #ff998c; }
```

The command only reads local heartbeat and notification preferences. Idle means
no fresh listener heartbeat file; it does not inspect other programs. It never
opens the microphone, starts a service, or prints sound names by default.
An optional --last-event flag exposes the latest saved sound only while history
is enabled. Be mindful of visible information on shared displays.
