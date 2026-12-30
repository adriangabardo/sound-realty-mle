"""HTTP performance benchmark suite for single and concurrent ``/predict`` requests."""

from concurrent.futures import ThreadPoolExecutor

import httpx2 as httpx
import pytest


def _run_concurrent_predict_benchmark(benchmark, api_base_url, payload, concurrency=10):
    """Execute a pedantic benchmark sending ``concurrency`` parallel ``POST /predict`` calls.

    Args:
        benchmark: ``pytest-benchmark`` fixture instance.
        api_base_url: Base URL of the running API service.
        payload: JSON body sent on every concurrent request.
        concurrency: Number of simultaneous worker threads and pooled connections.
    """
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )

    with (
        httpx.Client(base_url=api_base_url, timeout=30.0, limits=limits) as client,
        ThreadPoolExecutor(max_workers=concurrency) as executor,
    ):
        def send_one(_):
            response = client.post("/predict", json=payload)
            assert response.status_code == 200
            return response

        def send_concurrent_batch():
            return list(executor.map(send_one, range(concurrency)))

        benchmark.pedantic(send_concurrent_batch, warmup_rounds=2, rounds=10)


@pytest.mark.benchmark
def test_predict_single_request_benchmark(benchmark, http_client, sample_home_features):
    """Benchmark sequential single-request ``POST /predict`` latency on a full payload."""
    def call_predict():
        response = http_client.post("/predict", json=sample_home_features)
        assert response.status_code == 200
        return response

    benchmark.pedantic(call_predict, warmup_rounds=3, rounds=30)


@pytest.mark.benchmark
def test_predict_partial_single_request_benchmark(benchmark, http_client, payload_without):
    """Benchmark sequential single-request ``POST /predict`` latency with KNN imputation."""
    payload = payload_without(["bathrooms", "sqft_lot"])

    def call_predict():
        response = http_client.post("/predict", json=payload)
        assert response.status_code == 200
        return response

    benchmark.pedantic(call_predict, warmup_rounds=3, rounds=30)


@pytest.mark.benchmark
def test_predict_concurrent_requests_benchmark(benchmark, api_base_url, sample_home_features):
    """Benchmark a batch of 10 concurrent ``POST /predict`` requests on a full payload."""
    _run_concurrent_predict_benchmark(benchmark, api_base_url, sample_home_features)


@pytest.mark.benchmark
def test_predict_partial_concurrent_requests_benchmark(
    benchmark, api_base_url, payload_without
):
    """Benchmark a batch of 10 concurrent ``POST /predict`` requests with KNN imputation."""
    payload = payload_without(["bathrooms", "sqft_lot"])
    _run_concurrent_predict_benchmark(benchmark, api_base_url, payload)
