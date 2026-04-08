"""
Locust load-testing / DDoS simulation file.

Run with:
    locust -f simulation/locustfile.py --host http://127.0.0.1:8888

Then open http://localhost:8089 in a browser to configure users, spawn rate,
and observe live charts.

For headless operation:
    locust -f simulation/locustfile.py --host http://127.0.0.1:8888 \
           --headless -u 200 -r 20 --run-time 60s
"""

from __future__ import annotations

import random
import string

from locust import HttpUser, between, task, tag


def _random_payload(size: int = 512) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=size))


class NormalUser(HttpUser):
    """Simulates legitimate, low-frequency user traffic."""

    weight = 1  # relative probability of spawning
    wait_time = between(1.0, 3.0)

    @tag("benign")
    @task(5)
    def browse_home(self):
        self.client.get("/", name="[benign] GET /")

    @tag("benign")
    @task(3)
    def fetch_data(self):
        self.client.get("/api/data", name="[benign] GET /api/data")

    @tag("benign")
    @task(1)
    def search(self):
        q = random.choice(["hello", "world", "test", "news"])
        self.client.get(f"/api/search?q={q}", name="[benign] GET /api/search")


class AttackerUser(HttpUser):
    """
    Simulates an HTTP flood attacker — high-rate requests with
    randomised headers and varied endpoints.
    """

    weight = 5  # spawn 5× more attackers than normal users
    wait_time = between(0.01, 0.1)  # very fast

    def on_start(self):
        """Set randomised user-agent on session start."""
        ua = random.choice([
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "python-requests/2.31.0",
            "curl/7.88.1",
            "Mozilla/5.0 (Linux; Android 13)",
        ])
        self.client.headers.update({"User-Agent": ua})

    # ---- GET flood ----
    @tag("attack", "get_flood")
    @task(10)
    def flood_home(self):
        self.client.get("/", name="[attack] GET /")

    @tag("attack", "get_flood")
    @task(8)
    def flood_data(self):
        self.client.get("/api/data", name="[attack] GET /api/data")

    @tag("attack", "get_flood")
    @task(6)
    def flood_compute(self):
        self.client.get("/api/compute", name="[attack] GET /api/compute")

    @tag("attack", "get_flood")
    @task(4)
    def flood_slow(self):
        self.client.get("/api/slow", name="[attack] GET /api/slow")

    @tag("attack", "get_flood")
    @task(3)
    def flood_search(self):
        self.client.get("/api/search?q=flood", name="[attack] GET /api/search")

    # ---- POST flood ----
    @tag("attack", "post_flood")
    @task(5)
    def flood_submit(self):
        self.client.post(
            "/api/submit",
            data=_random_payload(random.randint(256, 2048)),
            name="[attack] POST /api/submit",
        )

    # ---- Mixed burst ----
    @tag("attack", "mixed")
    @task(3)
    def mixed_burst(self):
        """Send a rapid burst of 5 requests."""
        for _ in range(5):
            path = random.choice(["/", "/api/data", "/api/compute", "/api/slow"])
            self.client.get(path, name="[attack] burst GET")


class SlowlorisUser(HttpUser):
    """
    Simulates a Slowloris-style attack — opens connections and
    sends partial requests slowly to exhaust server resources.
    """

    weight = 2
    wait_time = between(5.0, 15.0)

    @tag("attack", "slowloris")
    @task
    def slow_request(self):
        """Send request with a very long timeout to tie up a connection."""
        self.client.get(
            "/api/slow",
            timeout=30,
            name="[attack] slowloris GET /api/slow",
        )
