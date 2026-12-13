#!/bin/sh
# Zeigt die Einstellungen des bestehenden Stacks, die fuer .env gebraucht werden.
# Aufruf:  sh tools/inspect_existing.sh
echo "=== 1) Alte Bridge: Umgebungsvariablen (Token, Org, Bucket, MQTT-Login) ==="
docker inspect robustear-bridge --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null \
  | grep -iE 'influx|mqtt|token|org|bucket|user|pass|host' || echo "(robustear-bridge nicht gefunden)"
echo
echo "=== 2) Alte Bridge: was schreibt sie? (letzte Logzeilen) ==="
docker logs --tail 15 robustear-bridge 2>&1
echo
echo "=== 3) InfluxDB: Organisationen und Buckets ==="
docker exec influxdb influx org list 2>&1 | head -5
docker exec influxdb influx bucket list 2>&1 | head -15
echo
echo "=== 4) InfluxDB: Messungen im Bucket der alten Bridge (letzte 24 h) ==="
B=$(docker inspect robustear-bridge --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | grep -i bucket | head -1 | cut -d= -f2)
[ -n "$B" ] && docker exec influxdb influx query "import \"influxdata/influxdb/schema\" schema.measurements(bucket: \"$B\", start: -24h)" 2>&1 | head -20
echo
echo "=== 5) Mosquitto: Login noetig? ==="
docker exec mosquitto sh -c 'grep -vE "^\s*(#|$)" /mosquitto/config/mosquitto.conf' 2>&1
echo
echo "=== 6) Netzwerke der Container ==="
for c in mosquitto influxdb grafana robustear-bridge; do
  printf "%-18s " "$c"; docker inspect "$c" --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' 2>/dev/null
done
echo
echo "=== 7) Grafana-Version ==="
docker exec grafana grafana server -v 2>/dev/null || docker exec grafana grafana-server -v 2>/dev/null
