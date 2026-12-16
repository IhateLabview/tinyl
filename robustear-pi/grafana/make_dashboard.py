"""Erzeugt grafana/dashboards/robustear.json  (python3 grafana/make_dashboard.py).
Nur noetig, wenn man das Dashboard per Code aendern will - es kann auch direkt in Grafana bearbeitet werden."""
import json
import os

DS = {"type": "influxdb", "uid": "robustear-influx"}
B = "from(bucket: v.defaultBucket)"
RANGE = "|> range(start: v.timeRangeStart, stop: v.timeRangeStop)"
MODEL_MAP = [{"type": "value", "options": {
    "raw": {"text": "Rohdaten", "color": "orange", "index": 0},
    "light": {"text": "leicht gefiltert", "color": "blue", "index": 1},
    "strong": {"text": "stark gefiltert", "color": "purple", "index": 2},
    "transfer": {"text": "Transfer Learning", "color": "yellow", "index": 3}}}]

_id = [0]


def panel(ptype, title, x, y, w, h, query, **kw):
    _id[0] += 1
    p = {
        "id": _id[0], "type": ptype, "title": title, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": "A", "datasource": DS, "query": query}] if query else [],
        "fieldConfig": {"defaults": kw.pop("defaults", {}), "overrides": kw.pop("overrides", [])},
        "options": kw.pop("options", {}),
    }
    p.update(kw)
    return p


def stat_opts(text="value", color="value", fields=""):
    return {"reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": fields},
            "textMode": text, "colorMode": color, "graphMode": "none", "justifyMode": "center",
            "orientation": "auto", "showPercentChange": False, "wideLayout": True}


panels = []
DEV = 'r.device == "${device}"'
CLASS_COLORS = [{"type": "value", "options": {
    "hintergrund": {"text": "hintergrund", "color": "#808080", "index": 0},
    "klatschen": {"text": "KLATSCHEN", "color": "green", "index": 1},
    "pfeifen": {"text": "PFEIFEN", "color": "blue", "index": 2},
    "klopfen": {"text": "KLOPFEN", "color": "orange", "index": 3}}}]
ts_defaults = {"custom": {"lineWidth": 1, "fillOpacity": 10, "showPoints": "never", "spanNulls": True}}

# ------------------------------------------------------------------ Kopf: Modell + Bedingungen
panels.append(panel("stat", "Aktives Modell", 0, 0, 5, 4,
    f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "active_model" and r._field == "model") '
    f'|> last() |> keep(columns: ["_time", "_value"])',
    options=stat_opts(color="background", fields="/.*/"),
    defaults={"mappings": MODEL_MAP, "displayName": "Modell", "color": {"mode": "fixed", "fixedColor": "text"}}))
panels.append(panel("text", "Modell waehlen (oder SenseHat-Joystick links/rechts)", 5, 0, 11, 4, None,
    options={"mode": "markdown", "content":
        "**Modell waehlen:** &nbsp; [Rohdaten](http://${pihost}:8000/model/raw) &nbsp;|&nbsp; "
        "[leicht gefiltert](http://${pihost}:8000/model/light) &nbsp;|&nbsp; "
        "[stark gefiltert](http://${pihost}:8000/model/strong) &nbsp;|&nbsp; "
        "[Transfer Learning](http://${pihost}:8000/model/transfer) &nbsp; (oder SenseHat-Joystick links/rechts)"
        " &nbsp;&nbsp;&middot;&nbsp;&nbsp; [**Audio-Ausschnitte anhoeren und pruefen**](http://${pihost}:8000/clips)"
        " &nbsp;&middot;&nbsp; [Status ML-Dienst](http://${pihost}:8000/)"}, datasource=None))
panels.append(panel("stat", "Messbedingungen (SenseHat)", 16, 0, 8, 4,
    f'{B} |> range(start: -10m) |> filter(fn: (r) => r._measurement == "env") '
    f'|> last() |> keep(columns: ["_time", "_value", "_field"])',
    options={**stat_opts(), "textMode": "value_and_name"},
    overrides=[
        {"matcher": {"id": "byName", "options": "temperature"}, "properties": [
            {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "Temperatur"}, {"id": "decimals", "value": 1}]},
        {"matcher": {"id": "byName", "options": "humidity"}, "properties": [
            {"id": "unit", "value": "humidity"}, {"id": "displayName", "value": "Feuchte"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "pressure"}, "properties": [
            {"id": "unit", "value": "pressurehpa"}, {"id": "displayName", "value": "Druck"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "cpu_temp"}, "properties": [
            {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "CPU Pi"}, {"id": "decimals", "value": 0}]}],
    defaults={"color": {"mode": "fixed", "fixedColor": "blue"}}))

# ------------------------------------------------------------------ Live-Block je Geraet (Zeile wird pro ESP32 wiederholt)
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "Live: $device", "repeat": "device",
               "collapsed": False, "gridPos": {"x": 0, "y": 4, "w": 24, "h": 1}, "panels": []})
panels.append(panel("stat", "Erkannte Klasse", 0, 5, 6, 6,
    f'{B} |> range(start: -30s) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "class" and {DEV}) '
    f'|> group() |> sort(columns: ["_time"]) |> last() |> keep(columns: ["_time", "_value"])',
    options=stat_opts(color="background", fields="/.*/"),
    defaults={"noValue": "- keine Daten -", "mappings": CLASS_COLORS, "displayName": "Klasse",
              "color": {"mode": "fixed", "fixedColor": "#808080"}}))
panels.append(panel("gauge", "Konfidenz", 6, 5, 4, 6,
    f'{B} |> range(start: -30s) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "confidence" and {DEV}) '
    f'|> group() |> sort(columns: ["_time"]) |> last() |> keep(columns: ["_time", "_value"])',
    options={"reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
             "showThresholdLabels": False, "showThresholdMarkers": True},
    defaults={"unit": "percentunit", "min": 0, "max": 1, "decimals": 0, "displayName": "Konfidenz",
              "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None},
                             {"color": "yellow", "value": 0.6}, {"color": "green", "value": 0.8}]}}))
panels.append(panel("bargauge", "Wahrscheinlichkeit je Klasse", 10, 5, 6, 6,
    f'import "strings"\n{B} |> range(start: -30s) |> filter(fn: (r) => r._measurement == "prediction" and r._field =~ /^p_/ and {DEV}) '
    f'|> group(columns: ["_field"]) |> sort(columns: ["_time"]) |> last() '
    f'|> map(fn: (r) => ({{r with _field: strings.trimPrefix(v: r._field, prefix: "p_")}})) '
    f'|> keep(columns: ["_value", "_field"])',
    options={"reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
             "orientation": "horizontal", "displayMode": "basic", "showUnfilled": True, "valueMode": "color"},
    defaults={"unit": "percentunit", "min": 0, "max": 1, "decimals": 0, "displayName": "${__field.name}",
              "color": {"mode": "thresholds"},
              "thresholds": {"mode": "absolute", "steps": [{"color": "#808080", "value": None},
                             {"color": "yellow", "value": 0.4}, {"color": "green", "value": 0.8}]}}))
panels.append(panel("bargauge", "Pegel jetzt (RMS)", 16, 5, 4, 6,
    f'{B} |> range(start: -10s) |> filter(fn: (r) => r._measurement == "level" and {DEV} '
    f'and (r._field == "rms_l" or r._field == "rms_r")) |> last() |> keep(columns: ["_value", "_field"])',
    options={"reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
             "orientation": "vertical", "displayMode": "lcd", "showUnfilled": True, "valueMode": "text"},
    defaults={"unit": "dB", "min": -96, "max": 0, "decimals": 0,
              "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None},
                             {"color": "yellow", "value": -12}, {"color": "red", "value": -3}]}},
    overrides=[{"matcher": {"id": "byName", "options": "rms_l"}, "properties": [{"id": "displayName", "value": "L"}]},
               {"matcher": {"id": "byName", "options": "rms_r"}, "properties": [{"id": "displayName", "value": "R"}]}]))
st_status = panel("stat", "Zustand", 20, 5, 4, 6, None,
    options={**stat_opts(text="value_and_name"), "orientation": "horizontal"},
    defaults={"color": {"mode": "fixed", "fixedColor": "text"}},
    overrides=[
        {"matcher": {"id": "byName", "options": "ESP32"}, "properties": [
            {"id": "mappings", "value": [{"type": "value", "options": {
                "1": {"text": "online", "color": "green"}, "0": {"text": "offline", "color": "red"}}}]},
            {"id": "color", "value": {"mode": "thresholds"}}]},
        {"matcher": {"id": "byName", "options": "Latenz"}, "properties": [
            {"id": "unit", "value": "ms"}, {"id": "decimals", "value": 1}]},
        {"matcher": {"id": "byName", "options": "verloren/min"}, "properties": [
            {"id": "decimals", "value": 0}, {"id": "color", "value": {"mode": "thresholds"}},
            {"id": "thresholds", "value": {"mode": "absolute", "steps": [
                {"color": "green", "value": None}, {"color": "red", "value": 1}]}}]}])
st_status["options"]["colorMode"] = "value"
st_status["targets"] = [
    {"refId": "A", "datasource": DS, "query":
        f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "esp_status" and r._field == "online" and {DEV}) '
        f'|> last() |> keep(columns: ["_value"]) |> rename(columns: {{_value: "ESP32"}})'},
    {"refId": "B", "datasource": DS, "query":
        f'{B} |> range(start: -1m) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "latency_ms" and {DEV}) '
        f'|> group() |> mean() |> keep(columns: ["_value"]) |> rename(columns: {{_value: "Latenz"}})'},
    {"refId": "C", "datasource": DS, "query":
        f'{B} |> range(start: -1m) |> filter(fn: (r) => r._measurement == "stream" and r._field == "lost" and {DEV}) '
        f'|> sum() |> keep(columns: ["_value"]) |> rename(columns: {{_value: "verloren/min"}})'}]
panels.append(st_status)
panels.append(panel("state-timeline", "Erkannte Klassen (Verlauf, Klick = Audio anhoeren)", 0, 11, 12, 6,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "prediction" and r._field == "class" and {DEV}) '
    f'|> group() |> sort(columns: ["_time"]) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: last, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value"]) |> rename(columns: {{_value: "Klasse"}})',
    defaults={"mappings": CLASS_COLORS, "color": {"mode": "fixed", "fixedColor": "#808080"},
              "custom": {"fillOpacity": 80, "lineWidth": 0},
              "links": [{"title": "Audio zu diesem Zeitpunkt anhoeren und pruefen", "targetBlank": True,
                         "url": "http://${pihost}:8000/clips?dev=${device}&t=${__value.time}"}]},
    options={"showValue": "auto", "mergeValues": True, "rowHeight": 0.8, "alignValue": "left",
             "legend": {"showLegend": False, "displayMode": "list", "placement": "bottom"}}))
panels.append(panel("timeseries", "Pegelverlauf (dBFS, DC entfernt; gestrichelt = Spitze)", 12, 11, 12, 6,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "level" and {DEV} and r._field =~ /^(rms|peak)_/) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: max, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value", "_field"])',
    defaults={**ts_defaults, "unit": "dB", "min": -96, "max": 0},
    overrides=[{"matcher": {"id": "byRegexp", "options": "peak.*"},
                "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [4, 4]}},
                               {"id": "custom.fillOpacity", "value": 0}]},
               *[{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": t}]}
                 for n, t in [("rms_l", "RMS L"), ("rms_r", "RMS R"), ("peak_l", "Spitze L"), ("peak_r", "Spitze R")]]],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
             "tooltip": {"mode": "multi", "sort": "none"}}))

# ------------------------------------------------------------------ Modellvergleich
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "Modellvergleich (python -m robustear.evaluate)",
               "collapsed": False, "gridPos": {"x": 0, "y": 17, "w": 24, "h": 1}, "panels": []})
EVAL = f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "model_eval"'
bar_opts = {"orientation": "auto", "showValue": "always", "groupWidth": 0.7, "barWidth": 0.9,
            "xTickLabelRotation": 0, "stacking": "none", "fullHighlight": False,
            "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi", "sort": "none"}}
panels.append(panel("barchart", "Accuracy und Macro-F1 (Testdaten, ohne Stoerung)", 0, 18, 8, 9,
    f'{EVAL} and r.snr == "clean" and (r._field == "accuracy" or r._field == "f1")) '
    f'|> last() |> group() |> pivot(rowKey: ["model"], columnKey: ["_field"], valueColumn: "_value") '
    f'|> keep(columns: ["model", "accuracy", "f1"])',
    options={**bar_opts, "xField": "model"},
    defaults={"min": 0, "max": 1, "decimals": 2, "mappings": MODEL_MAP, "color": {"mode": "palette-classic"}}))
panels.append(panel("barchart", "Robustheit: Accuracy bei Stoergeraeuschen (SNR)", 8, 18, 10, 9,
    f'{EVAL} and r._field == "accuracy") |> last() |> group() '
    f'|> pivot(rowKey: ["snr"], columnKey: ["model"], valueColumn: "_value") '
    f'|> sort(columns: ["snr"], desc: true) |> keep(columns: ["snr", "raw", "light", "strong", "transfer"])',
    options={**bar_opts, "xField": "snr"},
    defaults={"min": 0, "max": 1, "decimals": 2, "color": {"mode": "palette-classic"}},
    overrides=[{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": t}]}
               for n, t in [("raw", "Rohdaten"), ("light", "leicht gefiltert"),
                            ("strong", "stark gefiltert"), ("transfer", "Transfer Learning")]]))
panels.append(panel("barchart", "Latenz pro 1-s-Fenster auf dem Pi", 18, 18, 6, 9,
    f'{EVAL} and r.snr == "clean" and r._field == "latency_ms") |> last() |> group() '
    f'|> keep(columns: ["model", "_value"]) |> rename(columns: {{_value: "Latenz"}})',
    options={**bar_opts, "xField": "model", "legend": {"showLegend": False, "displayMode": "list", "placement": "bottom"}},
    defaults={"unit": "ms", "decimals": 1, "mappings": MODEL_MAP, "color": {"mode": "fixed", "fixedColor": "orange"}}))
panels.append(panel("table", "Ergebnisuebersicht", 0, 27, 16, 6,
    f'{EVAL} and r.snr == "clean") |> last() |> toFloat() |> group() '
    f'|> pivot(rowKey: ["model"], columnKey: ["_field"], valueColumn: "_value") '
    f'|> keep(columns: ["model", "accuracy", "f1", "robustness", "latency_ms", "n_test", "_time"])',
    defaults={"mappings": MODEL_MAP, "custom": {"align": "center"}},
    overrides=[
        {"matcher": {"id": "byName", "options": "model"}, "properties": [{"id": "displayName", "value": "Modell"}]},
        {"matcher": {"id": "byName", "options": "accuracy"}, "properties": [{"id": "displayName", "value": "Accuracy"}, {"id": "decimals", "value": 3}]},
        {"matcher": {"id": "byName", "options": "f1"}, "properties": [{"id": "displayName", "value": "Macro-F1"}, {"id": "decimals", "value": 3}]},
        {"matcher": {"id": "byName", "options": "robustness"}, "properties": [{"id": "displayName", "value": "Robustheit (Acc. 20..0 dB)"}, {"id": "decimals", "value": 3}]},
        {"matcher": {"id": "byName", "options": "latency_ms"}, "properties": [{"id": "displayName", "value": "Latenz [ms]"}, {"id": "decimals", "value": 1}]},
        {"matcher": {"id": "byName", "options": "n_test"}, "properties": [{"id": "displayName", "value": "Testfenster"}]},
        {"matcher": {"id": "byName", "options": "_time"}, "properties": [{"id": "displayName", "value": "evaluiert am"}]}],
    options={"showHeader": True, "cellHeight": "sm"}))

panels.append(panel("barchart", "Testdaten vs. live geprueft (Anteil richtig)", 16, 27, 8, 6,
    f'live = {B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "review" and r._field == "correct") '
    f'|> group(columns: ["model"]) |> mean() |> map(fn: (r) => ({{model: r.model, _field: "live geprueft", _value: float(v: r._value)}}))\n'
    f'test = {EVAL} and r.snr == "clean" and r._field == "accuracy") |> last() '
    f'|> map(fn: (r) => ({{model: r.model, _field: "Testdaten", _value: float(v: r._value)}}))\n'
    f'union(tables: [test, live]) |> group() |> pivot(rowKey: ["model"], columnKey: ["_field"], valueColumn: "_value")',
    options={**bar_opts, "xField": "model"},
    defaults={"min": 0, "max": 1, "decimals": 2, "mappings": MODEL_MAP, "color": {"mode": "palette-classic"}}))

# ------------------------------------------------------------------ Lernkurve
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "Lernkurve: wie viele Aufnahmen braucht es? (python -m robustear.lernkurve)",
               "collapsed": False, "gridPos": {"x": 0, "y": 33, "w": 24, "h": 1}, "panels": []})
LC = f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "learning_curve"'
MODEL_NAMES = [{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": t}]}
               for n, t in [("raw", "Rohdaten"), ("light", "leicht gefiltert"),
                            ("strong", "stark gefiltert"), ("transfer", "Transfer Learning")]]
for x, field, title in ((0, "accuracy", "Accuracy (Testdaten) je Anzahl Aufnahmen pro Klasse"),
                        (12, "acc_10db", "Accuracy bei 10 dB Stoergeraeusch je Anzahl Aufnahmen pro Klasse")):
    panels.append(panel("barchart", title, x, 34, 12, 9,
        f'{LC} and r._field == "{field}") |> last() |> group() '
        f'|> pivot(rowKey: ["n_clips"], columnKey: ["model"], valueColumn: "_value") '
        f'|> sort(columns: ["n_clips"]) |> keep(columns: ["n_clips", "raw", "light", "strong"])',
        options={**bar_opts, "xField": "n_clips"},
        defaults={"min": 0, "max": 1, "decimals": 2, "color": {"mode": "palette-classic"}},
        overrides=MODEL_NAMES))

# ------------------------------------------------------------------ System
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "System", "collapsed": False,
               "gridPos": {"x": 0, "y": 43, "w": 24, "h": 1}, "panels": []})
panels.append(panel("timeseries", "Uebertragung ESP32 -> Pi je Geraet (Bloecke/s, verloren/s)", 0, 44, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "stream" and (r._field == "blocks" or r._field == "lost")) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) |> keep(columns: ["_time", "_value", "_field", "device"])',
    defaults=ts_defaults,
    overrides=[{"matcher": {"id": "byName", "options": "lost"}, "properties": [
        {"id": "color", "value": {"mode": "fixed", "fixedColor": "red"}}]}],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))
panels.append(panel("timeseries", "Latenz live je Geraet (ms)", 8, 44, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "prediction" and r._field == "latency_ms") '
    f'|> group(columns: ["device"]) |> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value", "device"])',
    defaults={**ts_defaults, "unit": "ms", "displayName": "${__field.labels.device}"},
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))
panels.append(panel("timeseries", "Messbedingungen (Verlauf)", 16, 44, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "env" and (r._field == "temperature" or r._field == "humidity")) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) |> keep(columns: ["_time", "_value", "_field"])',
    defaults=ts_defaults,
    overrides=[{"matcher": {"id": "byName", "options": "temperature"}, "properties": [
        {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "Temperatur"}]},
        {"matcher": {"id": "byName", "options": "humidity"}, "properties": [
            {"id": "unit", "value": "humidity"}, {"id": "displayName", "value": "Luftfeuchte"},
            {"id": "custom.axisPlacement", "value": "right"}]}],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))

# ------------------------------------------------------------------ Layout: Platz fuer neue Panels schaffen
for p in panels:
    y = p["gridPos"]["y"]
    p["gridPos"]["y"] = y + (2 if 4 <= y < 17 else 9 if y >= 17 else 0)
for p in panels[:3]:          # Kopf: Aktives Modell | Modellwahl | Messbedingungen
    p["gridPos"].update({0: {"w": 4}, 1: {"x": 0, "y": 4, "w": 24, "h": 2}, 2: {"x": 16, "w": 8}}[panels.index(p)])
panels[1]["title"] = ""

ACTIVE = (f'act = {B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "active_model" and r._field == "model") '
          f'|> last() |> findColumn(fn: (key) => true, column: "_value")\n'
          f'm = if length(arr: act) > 0 then act[0] else ""\n')
panels.append(panel("stat", "Aktives Modell: Ergebnis auf den Testdaten", 4, 0, 8, 4,
    ACTIVE + f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "model_eval" and r.snr == "clean" and r.model == m '
    f'and (r._field == "accuracy" or r._field == "f1" or r._field == "robustness" or r._field == "latency_ms")) '
    f'|> last() |> toFloat() |> group() |> pivot(rowKey: ["model"], columnKey: ["_field"], valueColumn: "_value") '
    f'|> keep(columns: ["accuracy", "f1", "robustness", "latency_ms"])',
    options={**stat_opts(text="value_and_name"), "colorMode": "value"},
    defaults={"noValue": "noch nicht evaluiert", "decimals": 3, "color": {"mode": "thresholds"},
              "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None},
                             {"color": "yellow", "value": 0.7}, {"color": "green", "value": 0.9}]}},
    overrides=[
        {"matcher": {"id": "byName", "options": "accuracy"}, "properties": [{"id": "displayName", "value": "Accuracy"}]},
        {"matcher": {"id": "byName", "options": "f1"}, "properties": [{"id": "displayName", "value": "F1"}]},
        {"matcher": {"id": "byName", "options": "robustness"}, "properties": [{"id": "displayName", "value": "Robustheit"}]},
        {"matcher": {"id": "byName", "options": "latency_ms"}, "properties": [
            {"id": "displayName", "value": "Latenz"}, {"id": "unit", "value": "ms"}, {"id": "decimals", "value": 1},
            {"id": "color", "value": {"mode": "fixed", "fixedColor": "text"}}]}]))
live_rev = panel("stat", "Aktives Modell: live geprueft", 12, 0, 4, 4, None,
    options={**stat_opts(text="value_and_name"), "colorMode": "value"},
    defaults={"noValue": "noch nichts geprueft", "color": {"mode": "fixed", "fixedColor": "text"}},
    overrides=[
        {"matcher": {"id": "byName", "options": "richtig"}, "properties": [
            {"id": "unit", "value": "percentunit"}, {"id": "decimals", "value": 0}, {"id": "color", "value": {"mode": "thresholds"}},
            {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None},
                                          {"color": "yellow", "value": 0.7}, {"color": "green", "value": 0.9}]}}]},
        {"matcher": {"id": "byName", "options": "geprueft"}, "properties": [{"id": "decimals", "value": 0}]}])
REV = f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "review" and r._field == "correct" and r.model == m) |> group() '
live_rev["targets"] = [
    {"refId": "A", "datasource": DS, "query": ACTIVE + REV + '|> toFloat() |> mean() |> keep(columns: ["_value"]) |> rename(columns: {_value: "richtig"})'},
    {"refId": "B", "datasource": DS, "query": ACTIVE + REV + '|> count() |> keep(columns: ["_value"]) |> rename(columns: {_value: "geprueft"})'}]
panels.append(live_rev)

# Tabelle der Audio-Ausschnitte im Live-Block (unter Verlauf/Pegel)
panels.append(panel("table", "Gespeicherte Audio-Ausschnitte im Zeitraum (Klick = anhoeren und pruefen)", 0, 19, 24, 7,
    f'import "join"\nimport "array"\n'
    f'clips = {B} {RANGE} |> filter(fn: (r) => r._measurement == "audio_clip" and {DEV}) '
    f'|> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> group() '
    f'|> keep(columns: ["_time", "class", "confidence", "reason", "model", "rms_db"])\n'
    f'rev = {B} {RANGE} |> filter(fn: (r) => r._measurement == "review" and {DEV}) '
    f'|> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> group() |> keep(columns: ["_time", "truth", "correct"])\n'
    # join braucht auf beiden Seiten mind. 1 Zeile -> Platzhalter (1970) anhaengen und danach entfernen
    f'leerL = array.from(rows: [{{_time: 1970-01-01T00:00:00Z, class: "", confidence: 0.0, reason: "", model: "", rms_db: 0.0}}])\n'
    f'leerR = array.from(rows: [{{_time: 1970-01-01T00:00:00Z, truth: "", correct: -1}}])\n'
    f'join.left(left: union(tables: [clips, leerL]) |> group(), right: union(tables: [rev, leerR]) |> group(), '
    f'on: (l, r) => l._time == r._time, as: (l, r) => ({{l with geprueft: '
    f'if not exists r.correct then "-" else if r.correct == 1 then "richtig" else "falsch, war " + r.truth}})) '
    f'|> filter(fn: (r) => r._time > 1971-01-01T00:00:00Z) '
    f'|> sort(columns: ["_time"], desc: true) |> limit(n: 100) '
    f'|> map(fn: (r) => ({{r with t_ms: string(v: int(v: r._time) / 1000000)}})) '
    f'|> keep(columns: ["_time", "class", "confidence", "reason", "geprueft", "model", "rms_db", "t_ms"])',
    defaults={"custom": {"align": "left"},
              "links": [{"title": "anhoeren und pruefen", "targetBlank": True,
                         "url": "http://${pihost}:8000/clips?dev=${device}&t=${__data.fields.t_ms}"}]},
    overrides=[
        {"matcher": {"id": "byName", "options": "_time"}, "properties": [{"id": "displayName", "value": "Zeit"}]},
        {"matcher": {"id": "byName", "options": "class"}, "properties": [
            {"id": "displayName", "value": "erkannt"}, {"id": "mappings", "value": CLASS_COLORS},
            {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
        {"matcher": {"id": "byName", "options": "confidence"}, "properties": [
            {"id": "displayName", "value": "Konfidenz"}, {"id": "unit", "value": "percentunit"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "reason"}, "properties": [{"id": "displayName", "value": "Grund"}]},
        {"matcher": {"id": "byName", "options": "geprueft"}, "properties": [{"id": "displayName", "value": "geprueft"}]},
        {"matcher": {"id": "byName", "options": "model"}, "properties": [
            {"id": "displayName", "value": "Modell"}, {"id": "mappings", "value": MODEL_MAP}]},
        {"matcher": {"id": "byName", "options": "rms_db"}, "properties": [
            {"id": "displayName", "value": "Pegel"}, {"id": "unit", "value": "dB"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "t_ms"}, "properties": [{"id": "custom.hidden", "value": True}]}],
    options={"showHeader": True, "cellHeight": "sm", "footer": {"show": False}}))
# Grafana ordnet Panels einer Zeile nach Position zu -> nach (y, x) sortieren
panels.sort(key=lambda p: (p["gridPos"]["y"], p["gridPos"]["x"]))

dash = {
    "uid": "robustear", "title": "RobustEar - Geraeuscherkennung", "tags": ["robustear"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
    "refresh": "1s", "time": {"from": "now-2m", "to": "now"},
    "timepicker": {"refresh_intervals": ["1s", "2s", "5s", "10s", "30s", "1m"]},
    "templating": {"list": [{
        "name": "device", "label": "ESP32", "type": "query", "datasource": DS,
        "query": 'import "influxdata/influxdb/schema"\nschema.tagValues(bucket: v.defaultBucket, tag: "device", '
                 'predicate: (r) => r._measurement == "level" or r._measurement == "prediction", start: -7d)',
        "definition": "Geraete-IDs der letzten 7 Tage", "refresh": 2, "multi": True, "includeAll": True,
        "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "sort": 1, "hide": 0}, {
        "name": "pihost", "label": "Pi-Adresse (fuer Modellwahl)", "type": "textbox",
        "query": "raspberrypi.local", "current": {"text": "raspberrypi.local", "value": "raspberrypi.local"},
        "options": [{"selected": True, "text": "raspberrypi.local", "value": "raspberrypi.local"}], "hide": 0}]},
    "annotations": {"list": []},
    "panels": panels,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboards", "robustear.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(dash, f, indent=1, ensure_ascii=False)
print(f"geschrieben: {out} ({len(panels)} Panels)")
