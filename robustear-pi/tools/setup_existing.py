#!/usr/bin/env python3
"""Richtet RobustEar in einem BESTEHENDEN InfluxDB/Grafana ein (nur Python-Standardbibliothek).

    python3 tools/setup_existing.py

1. legt in InfluxDB den Bucket INFLUX_BUCKET an (falls noch nicht vorhanden)
2. legt in Grafana die Flux-Datenquelle "RobustEar InfluxDB" an (bzw. aktualisiert sie)
3. importiert das Dashboard grafana/dashboards/robustear.json
Werte kommen aus .env (INFLUX_TOKEN, INFLUX_ORG, INFLUX_BUCKET, GRAFANA_USER, GRAFANA_PASSWORD).
"""
import base64
import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env():
    env = {}
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        sys.exit("Keine .env gefunden - zuerst: cp .env.example .env und Werte eintragen")
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def host_ip():
    try:
        return subprocess.check_output(["hostname", "-I"], text=True).split()[0]
    except Exception:  # noqa: BLE001
        return socket.gethostbyname(socket.gethostname())


def req(method, url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            txt = resp.read().decode()
            return resp.status, (json.loads(txt) if txt else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode()
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, {"message": txt}
    except urllib.error.URLError as e:
        sys.exit(f"{url} nicht erreichbar: {e.reason}")


def main():
    env = load_env()
    for k in ("INFLUX_TOKEN", "INFLUX_ORG", "INFLUX_BUCKET"):
        if not env.get(k) or env[k].startswith("bitte-aendern"):
            sys.exit(f"{k} in .env setzen (siehe tools/inspect_existing.sh)")
    ip = host_ip()
    influx = env.get("INFLUX_URL_LOCAL", "http://localhost:8086")
    influx_for_grafana = env.get("INFLUX_URL_FOR_GRAFANA", f"http://{ip}:8086")
    grafana = env.get("GRAFANA_URL", "http://localhost:3000")
    th = {"Authorization": f"Token {env['INFLUX_TOKEN']}"}

    # ---------------------------------------------------------------- 1) InfluxDB
    st, orgs = req("GET", f"{influx}/api/v2/orgs?org={urllib.request.quote(env['INFLUX_ORG'])}", headers=th)
    if st != 200 or not orgs.get("orgs"):
        sys.exit(f"InfluxDB: Organisation '{env['INFLUX_ORG']}' nicht gefunden oder Token ungueltig ({st}: {orgs.get('message')})")
    org_id = orgs["orgs"][0]["id"]
    st, b = req("GET", f"{influx}/api/v2/buckets?name={urllib.request.quote(env['INFLUX_BUCKET'])}&orgID={org_id}", headers=th)
    if st == 200 and b.get("buckets"):
        print(f"[ok] InfluxDB-Bucket '{env['INFLUX_BUCKET']}' existiert")
    else:
        st, b = req("POST", f"{influx}/api/v2/buckets", {
            "orgID": org_id, "name": env["INFLUX_BUCKET"],
            "retentionRules": [{"type": "expire", "everySeconds": 30 * 86400}]}, th)
        if st not in (200, 201):
            sys.exit(f"Bucket anlegen fehlgeschlagen ({st}): {b.get('message')}")
        print(f"[neu] InfluxDB-Bucket '{env['INFLUX_BUCKET']}' angelegt (30 Tage Aufbewahrung)")

    # ---------------------------------------------------------------- 2) Grafana-Datenquelle
    user, pw = env.get("GRAFANA_USER", "admin"), env.get("GRAFANA_PASSWORD", "admin")
    gh = {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()}
    st, me = req("GET", f"{grafana}/api/user", headers=gh)
    if st != 200:
        sys.exit(f"Grafana-Login fehlgeschlagen ({st}) - GRAFANA_USER/GRAFANA_PASSWORD in .env pruefen")
    ds = {
        "name": "RobustEar InfluxDB", "uid": "robustear-influx", "type": "influxdb", "access": "proxy",
        "url": influx_for_grafana, "isDefault": False,
        "jsonData": {"version": "Flux", "organization": env["INFLUX_ORG"],
                     "defaultBucket": env["INFLUX_BUCKET"], "tlsSkipVerify": True},
        "secureJsonData": {"token": env["INFLUX_TOKEN"]},
    }
    st, _ = req("GET", f"{grafana}/api/datasources/uid/robustear-influx", headers=gh)
    if st == 200:
        st, r = req("PUT", f"{grafana}/api/datasources/uid/robustear-influx", ds, gh)
        verb = "aktualisiert"
    else:
        st, r = req("POST", f"{grafana}/api/datasources", ds, gh)
        verb = "angelegt"
    if st not in (200, 201):
        sys.exit(f"Datenquelle konnte nicht gespeichert werden ({st}): {r.get('message')}")
    print(f"[ok] Grafana-Datenquelle 'RobustEar InfluxDB' {verb} -> {influx_for_grafana}")
    st, h = req("GET", f"{grafana}/api/datasources/uid/robustear-influx/health", headers=gh)
    if st == 200 and h.get("status") == "OK":
        print("[ok] Grafana erreicht InfluxDB")
    else:
        print(f"[!!] Grafana erreicht InfluxDB NICHT ({h.get('message')}). In .env "
              "INFLUX_URL_FOR_GRAFANA setzen, z.B. http://influxdb:8086 wenn beide im selben Docker-Netz sind.")

    # ---------------------------------------------------------------- 3) Dashboard
    with open(os.path.join(ROOT, "grafana", "dashboards", "robustear.json"), encoding="utf-8") as f:
        dash = json.load(f)
    dash.pop("id", None)
    for v in dash.get("templating", {}).get("list", []):
        if v["name"] == "pihost":
            v["query"] = ip
            v["current"] = {"text": ip, "value": ip}
            v["options"] = [{"selected": True, "text": ip, "value": ip}]
    st, r = req("POST", f"{grafana}/api/dashboards/db", {"dashboard": dash, "overwrite": True,
                                                       "message": "RobustEar import"}, gh)
    if st != 200:
        sys.exit(f"Dashboard-Import fehlgeschlagen ({st}): {r.get('message')}")
    print(f"[ok] Dashboard importiert: {grafana.replace('localhost', ip)}{r.get('url', '')}")


if __name__ == "__main__":
    main()
