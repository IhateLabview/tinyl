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
# ------------------------------------------------------------------ Live-Zeile
panels.append(panel("stat", "Erkannte Klasse", 0, 0, 7, 5,
    f'{B} |> range(start: -30s) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "class") '
    f'|> group() |> sort(columns: ["_time"]) |> last() |> keep(columns: ["_time", "_value"])',
    options=stat_opts(fields="/.*/"), defaults={"noValue": "- keine Daten -",
        "color": {"mode": "fixed", "fixedColor": "green"}, "displayName": "Klasse"}))
panels.append(panel("gauge", "Konfidenz", 7, 0, 4, 5,
    f'{B} |> range(start: -30s) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "confidence") '
    f'|> group() |> sort(columns: ["_time"]) |> last() |> keep(columns: ["_time", "_value"])',
    options={"reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
             "showThresholdLabels": False, "showThresholdMarkers": True},
    defaults={"unit": "percentunit", "min": 0, "max": 1, "decimals": 0, "displayName": "Konfidenz",
              "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None},
                             {"color": "yellow", "value": 0.6}, {"color": "green", "value": 0.8}]}}))
panels.append(panel("stat", "Aktives Modell", 11, 0, 5, 5,
    f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "active_model" and r._field == "model") '
    f'|> last() |> keep(columns: ["_time", "_value"])',
    options=stat_opts(color="background", fields="/.*/"),
    defaults={"mappings": MODEL_MAP, "displayName": "Modell", "color": {"mode": "fixed", "fixedColor": "text"}}))
panels.append(panel("stat", "Latenz (Filter + Merkmale + Inferenz)", 16, 0, 4, 5,
    f'{B} |> range(start: -1m) |> filter(fn: (r) => r._measurement == "prediction" and r._field == "latency_ms") '
    f'|> group() |> mean() |> keep(columns: ["_value"])',
    options=stat_opts(), defaults={"unit": "ms", "decimals": 1, "displayName": "Latenz",
        "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None},
                       {"color": "yellow", "value": 100}, {"color": "red", "value": 250}]}}))
panels.append(panel("stat", "ESP32", 20, 0, 4, 5,
    f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "esp_status" and r._field == "online") '
    f'|> last() |> keep(columns: ["_time", "_value", "device"])',
    options=stat_opts(color="background"),
    defaults={"mappings": [{"type": "value", "options": {
        "1": {"text": "online", "color": "green"}, "0": {"text": "offline", "color": "red"}}}],
        "displayName": "${__field.labels.device}"}))

panels.append(panel("text", "Modell waehlen (alternativ: SenseHat-Joystick links/rechts)", 0, 5, 24, 3, None,
    options={"mode": "markdown", "content":
        "### Aktives Modell: &nbsp; "
        "[Rohdaten](http://${pihost}:8000/model/raw) &nbsp;|&nbsp; "
        "[leicht gefiltert](http://${pihost}:8000/model/light) &nbsp;|&nbsp; "
        "[stark gefiltert](http://${pihost}:8000/model/strong) &nbsp;|&nbsp; "
        "[Transfer Learning](http://${pihost}:8000/model/transfer) &nbsp;&nbsp; "
        "<small>([Status](http://${pihost}:8000/))</small>"}, datasource=None))

# ------------------------------------------------------------------ Verlauf
ts_defaults = {"custom": {"lineWidth": 1, "fillOpacity": 10, "showPoints": "never", "spanNulls": True}}
panels.append(panel("timeseries", "Pegelverlauf beider Mikrofone (dBFS, DC entfernt)", 0, 8, 16, 8,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "level" and r._field =~ /^(rms|peak)_/) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: max, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value", "_field"])',
    defaults={**ts_defaults, "unit": "dB", "min": -96, "max": 0},
    overrides=[{"matcher": {"id": "byRegexp", "options": "peak.*"},
                "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [4, 4]}},
                               {"id": "custom.fillOpacity", "value": 0}]}],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
             "tooltip": {"mode": "multi", "sort": "none"}}))
panels.append(panel("stat", "Messbedingungen (SenseHat)", 16, 8, 8, 8,
    f'{B} |> range(start: -10m) |> filter(fn: (r) => r._measurement == "env") '
    f'|> last() |> keep(columns: ["_time", "_value", "_field"])',
    options={**stat_opts(), "orientation": "horizontal", "textMode": "value_and_name"},
    overrides=[
        {"matcher": {"id": "byName", "options": "temperature"}, "properties": [
            {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "Temperatur"}, {"id": "decimals", "value": 1}]},
        {"matcher": {"id": "byName", "options": "humidity"}, "properties": [
            {"id": "unit", "value": "humidity"}, {"id": "displayName", "value": "Luftfeuchte"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "pressure"}, "properties": [
            {"id": "unit", "value": "pressurehpa"}, {"id": "displayName", "value": "Luftdruck"}, {"id": "decimals", "value": 0}]},
        {"matcher": {"id": "byName", "options": "cpu_temp"}, "properties": [
            {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "CPU (Pi)"}, {"id": "decimals", "value": 0}]}],
    defaults={"color": {"mode": "fixed", "fixedColor": "blue"}}))

panels.append(panel("state-timeline", "Erkannte Klassen (Verlauf)", 0, 16, 16, 6,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "prediction" and r._field == "class") '
    f'|> group() |> sort(columns: ["_time"]) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: last, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value"]) |> rename(columns: {{_value: "Klasse"}})',
    defaults={"color": {"mode": "palette-classic"}, "custom": {"fillOpacity": 80, "lineWidth": 0}},
    options={"showValue": "auto", "mergeValues": True, "rowHeight": 0.8, "alignValue": "left",
             "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"}}))
panels.append(panel("timeseries", "Wahrscheinlichkeit je Klasse", 16, 16, 8, 6,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "prediction" and r._field =~ /^p_/) '
    f'|> group(columns: ["_field"]) |> aggregateWindow(every: v.windowPeriod, fn: max, createEmpty: false) '
    f'|> map(fn: (r) => ({{r with _field: strings.trimPrefix(v: r._field, prefix: "p_")}})) '
    f'|> keep(columns: ["_time", "_value", "_field"])',
    defaults={**ts_defaults, "unit": "percentunit", "min": 0, "max": 1},
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
             "tooltip": {"mode": "multi", "sort": "desc"}}))
panels[-1]["targets"][0]["query"] = 'import "strings"\n' + panels[-1]["targets"][0]["query"]

# ------------------------------------------------------------------ Modellvergleich
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "Modellvergleich (python -m robustear.evaluate)",
               "collapsed": False, "gridPos": {"x": 0, "y": 22, "w": 24, "h": 1}, "panels": []})
EVAL = f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "model_eval"'
bar_opts = {"orientation": "auto", "showValue": "always", "groupWidth": 0.7, "barWidth": 0.9,
            "xTickLabelRotation": 0, "stacking": "none", "fullHighlight": False,
            "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi", "sort": "none"}}
panels.append(panel("barchart", "Accuracy und Macro-F1 (Testdaten, ohne Stoerung)", 0, 23, 8, 9,
    f'{EVAL} and r.snr == "clean" and (r._field == "accuracy" or r._field == "f1")) '
    f'|> last() |> group() |> pivot(rowKey: ["model"], columnKey: ["_field"], valueColumn: "_value") '
    f'|> keep(columns: ["model", "accuracy", "f1"])',
    options={**bar_opts, "xField": "model"},
    defaults={"min": 0, "max": 1, "decimals": 2, "mappings": MODEL_MAP, "color": {"mode": "palette-classic"}}))
panels.append(panel("barchart", "Robustheit: Accuracy bei Stoergeraeuschen (SNR)", 8, 23, 10, 9,
    f'{EVAL} and r._field == "accuracy") |> last() |> group() '
    f'|> pivot(rowKey: ["snr"], columnKey: ["model"], valueColumn: "_value") '
    f'|> sort(columns: ["snr"], desc: true) |> keep(columns: ["snr", "raw", "light", "strong", "transfer"])',
    options={**bar_opts, "xField": "snr"},
    defaults={"min": 0, "max": 1, "decimals": 2, "color": {"mode": "palette-classic"}},
    overrides=[{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": t}]}
               for n, t in [("raw", "Rohdaten"), ("light", "leicht gefiltert"),
                            ("strong", "stark gefiltert"), ("transfer", "Transfer Learning")]]))
panels.append(panel("barchart", "Latenz pro 1-s-Fenster auf dem Pi", 18, 23, 6, 9,
    f'{EVAL} and r.snr == "clean" and r._field == "latency_ms") |> last() |> group() '
    f'|> keep(columns: ["model", "_value"]) |> rename(columns: {{_value: "Latenz"}})',
    options={**bar_opts, "xField": "model", "legend": {"showLegend": False, "displayMode": "list", "placement": "bottom"}},
    defaults={"unit": "ms", "decimals": 1, "mappings": MODEL_MAP, "color": {"mode": "fixed", "fixedColor": "orange"}}))
panels.append(panel("table", "Ergebnisuebersicht", 0, 32, 24, 6,
    f'{EVAL} and r.snr == "clean") |> last() |> group() '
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

# ------------------------------------------------------------------ Lernkurve
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "Lernkurve: wie viele Aufnahmen braucht es? (python -m robustear.lernkurve)",
               "collapsed": False, "gridPos": {"x": 0, "y": 38, "w": 24, "h": 1}, "panels": []})
LC = f'{B} |> range(start: -1y) |> filter(fn: (r) => r._measurement == "learning_curve"'
MODEL_NAMES = [{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": t}]}
               for n, t in [("raw", "Rohdaten"), ("light", "leicht gefiltert"),
                            ("strong", "stark gefiltert"), ("transfer", "Transfer Learning")]]
for x, field, title in ((0, "accuracy", "Accuracy (Testdaten) je Anzahl Aufnahmen pro Klasse"),
                        (12, "acc_10db", "Accuracy bei 10 dB Stoergeraeusch je Anzahl Aufnahmen pro Klasse")):
    panels.append(panel("barchart", title, x, 39, 12, 9,
        f'{LC} and r._field == "{field}") |> last() |> group() '
        f'|> pivot(rowKey: ["n_clips"], columnKey: ["model"], valueColumn: "_value") '
        f'|> sort(columns: ["n_clips"]) |> keep(columns: ["n_clips", "raw", "light", "strong"])',
        options={**bar_opts, "xField": "n_clips"},
        defaults={"min": 0, "max": 1, "decimals": 2, "color": {"mode": "palette-classic"}},
        overrides=MODEL_NAMES))

# ------------------------------------------------------------------ System
_id[0] += 1
panels.append({"id": _id[0], "type": "row", "title": "System", "collapsed": False,
               "gridPos": {"x": 0, "y": 48, "w": 24, "h": 1}, "panels": []})
panels.append(panel("timeseries", "Uebertragung ESP32 -> Pi (Bloecke/s, verloren/s)", 0, 49, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "stream" and (r._field == "blocks" or r._field == "lost")) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) |> keep(columns: ["_time", "_value", "_field"])',
    defaults=ts_defaults,
    overrides=[{"matcher": {"id": "byName", "options": "lost"}, "properties": [
        {"id": "color", "value": {"mode": "fixed", "fixedColor": "red"}}, {"id": "displayName", "value": "verloren"}]},
        {"matcher": {"id": "byName", "options": "blocks"}, "properties": [{"id": "displayName", "value": "empfangen"}]}],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))
panels.append(panel("timeseries", "Latenz live (ms)", 8, 49, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "prediction" and r._field =~ /_ms$/) '
    f'|> group(columns: ["_field"]) |> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) '
    f'|> keep(columns: ["_time", "_value", "_field"])',
    defaults={**ts_defaults, "unit": "ms"},
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))
panels.append(panel("timeseries", "Messbedingungen (Verlauf)", 16, 49, 8, 7,
    f'{B} {RANGE} |> filter(fn: (r) => r._measurement == "env" and (r._field == "temperature" or r._field == "humidity")) '
    f'|> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false) |> keep(columns: ["_time", "_value", "_field"])',
    defaults=ts_defaults,
    overrides=[{"matcher": {"id": "byName", "options": "temperature"}, "properties": [
        {"id": "unit", "value": "celsius"}, {"id": "displayName", "value": "Temperatur"}]},
        {"matcher": {"id": "byName", "options": "humidity"}, "properties": [
            {"id": "unit", "value": "humidity"}, {"id": "displayName", "value": "Luftfeuchte"},
            {"id": "custom.axisPlacement", "value": "right"}]}],
    options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi"}}))

dash = {
    "uid": "robustear", "title": "RobustEar - Geraeuscherkennung", "tags": ["robustear"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
    "refresh": "1s", "time": {"from": "now-5m", "to": "now"},
    "timepicker": {"refresh_intervals": ["1s", "2s", "5s", "10s", "30s", "1m"]},
    "templating": {"list": [{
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
