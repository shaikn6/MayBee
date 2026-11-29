"""Exercise the API from inside the offline CI container."""

import json
import os
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"


def request(path, *, key=None, body=None, timeout=5):
    headers = {}
    if key is not None:
        headers["X-API-Key"] = key
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    operation = Request(BASE_URL + path, data=data, headers=headers)
    try:
        with urlopen(operation, timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        with error:
            return error.code, error.read()


def wait_until_ready():
    deadline = monotonic() + 120
    while (remaining := deadline - monotonic()) > 0:
        try:
            status, _ = request("/readyz", timeout=min(2, remaining))
            if status == 200:
                print("GET /readyz returned 200")
                return
        except (URLError, TimeoutError):
            pass
        sleep(min(2, max(0, deadline - monotonic())))
    raise SystemExit("Container did not become ready within 120 seconds")


def main():
    wait_until_ready()
    key = os.environ["SMOKE_API_KEY"]
    for api_key, expected in ((None, 401), (key, 200)):
        status, _ = request("/api/users", key=api_key)
        assert status == expected, f"GET /api/users returned {status}, expected {expected}"
        print(f"GET /api/users returned {status} as expected")

    status, body = request("/api/sessions", key=key, body={"with_user": "u_ben"})
    assert status == 201, f"POST /api/sessions returned {status}, expected 201"
    session_id = json.loads(body)["session_id"]
    status, body = request(
        "/api/chat/analyze",
        key=key,
        body={"session_id": session_id, "sender_id": "u_ada", "text": "I understand how you feel."},
    )
    assert status == 200, f"POST /api/chat/analyze returned {status}, expected 200"
    telemetry = json.loads(body)["telemetry"]
    assert isinstance(telemetry["intent_label"], str) and telemetry["intent_label"], telemetry
    assert isinstance(telemetry["intent_scores"], dict) and len(telemetry["intent_scores"]) == 6, telemetry
    print("Created a session and received an intent label and six scores")


if __name__ == "__main__":
    main()
