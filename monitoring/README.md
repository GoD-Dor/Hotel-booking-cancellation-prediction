# Hotel API monitoring on Docker Desktop

Run Uvicorn on the Windows host on port 8000. From the repository root run
`docker compose -f monitoring/compose.yaml up -d`.
This separate Compose project does not build the API image.

Open http://localhost:9090/targets and http://localhost:9090/alerts.
The hotel-api target checks /metrics. The hotel-ready target checks the exporter itself.
Query probe_success{job="hotel-ready"} for actual readiness. With a missing model,
expect 0 and a HotelModelNotReady alert after about 30 seconds. Alert rules are local
to Prometheus. No external notifications are configured.

Grafana at http://localhost:3000 starts with admin / admin on a new volume.
Change the password at first sign-in. Open Dashboards > Hotel MLOps.
The API metrics use real requests only. No data for predictions is normal before traffic.
For a validation error, send an empty JSON object to /predict. A successful prediction
requires the approved artifact. The service records latency only when middleware gets a
response. Model output counts are predictions, not confirmed cancellations.

If hotel-api is DOWN, inspect the target error. The Windows host must be reachable
from Docker via host.docker.internal. Keep ports private. For diagnostics use
`docker compose -f monitoring/compose.yaml logs --tail 40`.
Stop monitoring with `docker compose -f monitoring/compose.yaml down`.
Grafana retains its named volume. Prometheus history is temporary.
This is a local development configuration. Pin the three tested image digests before release.
For Kubernetes replace the host scrape target with per-pod discovery.
