import json
import sys
import urllib.request
from pathlib import Path

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
MANIFEST = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
FIXTURE = MANIFEST["fixture"]


def check_endpoint(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=10) as resp:
        assert resp.status == 200, f"Expected 200 from {path}, got {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    health = check_endpoint("/health")
    assert health.get("status") == "ok", f"Unexpected health response: {health}"

    ready = check_endpoint("/ready")
    assert ready.get("status") == "ready", f"Unexpected ready response: {ready}"

    req = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=json.dumps(FIXTURE["input"]).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200, f"Expected 200 from /predict, got {resp.status}"
        result = json.loads(resp.read().decode("utf-8"))

    prob = result["cancellation_probability"]
    assert abs(prob - FIXTURE["probability"]) <= FIXTURE["tolerance"], (
        f"Probability {prob} outside tolerance of {FIXTURE['probability']}"
    )
    assert result["predicted_class"] == FIXTURE["class"], (
        f"Expected class {FIXTURE['class']}, got {result['predicted_class']}"
    )
    print("Smoke test passed:", json.dumps(result))


if __name__ == "__main__":
    main()
