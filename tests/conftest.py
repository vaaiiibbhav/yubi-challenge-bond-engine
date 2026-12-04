from hypothesis import HealthCheck, settings

# Derandomised: every run explores the same examples, so CI and reviewers see identical results.
settings.register_profile(
    "repro", derandomize=True, deadline=None, max_examples=150,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("repro")
