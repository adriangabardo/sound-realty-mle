from concurrent.futures import ThreadPoolExecutor

import httpx2 as httpx
import pytest


@pytest.mark.benchmark
def test_predict_single_request_benchmark(benchmark, http_client, sample_home_features):
    """Benchmark single POST /predict latency with the shared sample payload."""
    def call_predict():
        response = http_client.post("/predict", json=sample_home_features)
        assert response.status_code == 200
        return response

    benchmark.pedantic(call_predict, warmup_rounds=3, rounds=30)


@pytest.mark.benchmark
def test_predict_concurrent_requests_benchmark(benchmark, api_base_url, sample_home_features):
    """Benchmark 10 concurrent POST /predict requests with the shared sample payload."""
    concurrency = 10
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )

    with (
        httpx.Client(base_url=api_base_url, timeout=30.0, limits=limits) as client,
        ThreadPoolExecutor(max_workers=concurrency) as executor,
    ):
        def send_one(_):
            response = client.post("/predict", json=sample_home_features)
            assert response.status_code == 200
            return response

        def send_concurrent_batch():
            return list(executor.map(send_one, range(concurrency)))

        benchmark.pedantic(send_concurrent_batch, warmup_rounds=2, rounds=10)
