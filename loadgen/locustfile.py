import math
import os
import random
from locust import FastHttpUser, LoadTestShape, constant_throughput, task

PROFILE = os.getenv("KS_PROFILE", "wave")
BASE = float(os.getenv("KS_BASE", "8"))
PEAK = float(os.getenv("KS_PEAK", "60"))
PERIOD = float(os.getenv("KS_SEASON_S", "600"))
DURATION = float(os.getenv("KS_DURATION", "3600"))
SEED = int(os.getenv("KS_SEED", "42"))
WORK = os.getenv("KS_WORK", "20000")


class Client(FastHttpUser):
    wait_time = constant_throughput(1)
    network_timeout = 10.0
    connection_timeout = 5.0

    @task
    def work(self):
        self.client.get(f"/work?n={WORK}", name="/work")


def wave(t, base=BASE, peak=PEAK):
    return base + (peak - base) * 0.5 * (1 - math.cos(2 * math.pi * t / PERIOD))


class Shape(LoadTestShape):
    def __init__(self):
        super().__init__()
        self.rng = random.Random(SEED)
        self.cycle_amp = {}
        self.flash_at = self.rng.uniform(0.3, 0.7) * DURATION

    def amp(self, cycle):
        if cycle not in self.cycle_amp:
            self.cycle_amp[cycle] = self.rng.uniform(0.5, 1.2)
        return self.cycle_amp[cycle]

    def rate(self, t):
        if PROFILE == "wave":
            return wave(t)
        if PROFILE == "spike":
            r = wave(t)
            if 0.70 * PERIOD <= t % PERIOD < 0.70 * PERIOD + 45:
                r += PEAK
            return r
        if PROFILE == "flash":
            r = wave(t, BASE, BASE + 0.3 * (PEAK - BASE))
            if self.flash_at <= t < self.flash_at + 120:
                r = PEAK * 1.5
            return r
        if PROFILE == "step":
            return BASE if (t // PERIOD) % 2 == 0 else PEAK
        if PROFILE == "train":
            cycle = int(t // PERIOD)
            r = BASE + (wave(t) - BASE) * self.amp(cycle)
            r *= 1 + 0.1 * math.sin(2 * math.pi * t / 47)
            if self.rng.random() < 0.004:
                self.cycle_amp[("spike", int(t))] = t
            if any(isinstance(k, tuple) and 0 <= t - v < 40 for k, v in self.cycle_amp.items()):
                r += 0.8 * PEAK
            return max(r, 1.0)
        raise ValueError(PROFILE)

    def tick(self):
        t = self.get_run_time()
        if t >= DURATION:
            return None
        users = max(1, int(round(self.rate(t))))
        return users, max(50, users)
