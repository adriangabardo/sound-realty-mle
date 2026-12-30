# FastAPI Machine Learning Model Deployment

This project implements a RESTful API using FastAPI to deploy a machine learning model for predicting home prices based on various features. The model is trained on real estate data and can provide predictions based on user input.

## Project Structure

```
mle-project-challenge-2026
├── src
│   ├── main.py                # Entry point, lifespan startup, and request-timing middleware
│   ├── api
│   │   ├── __init__.py
│   │   └── endpoints.py       # API endpoints, Pydantic validation, and error handling
│   ├── model
│   │   ├── model.pkl          # Serialized machine learning model
│   │   └── model_features.json # Features required for predictions
│   ├── data
│   │   ├── kc_house_data.csv  # Historical home sales data (also used to fit imputer)
│   │   ├── zipcode_demographics.csv # Demographic data joined by zipcode
│   │   └── future_unseen_examples.csv # Examples for testing the API
│   └── utils
│       ├── __init__.py
│       ├── config.py          # Environment-configurable paths and log level
│       ├── imputation.py      # Scaled KNN imputer for partial payloads
│       ├── loader.py          # Utility functions for loading model and demographics
│       └── predictor.py       # In-memory predictor with startup artifacts and LRU cache
├── pyproject.toml             # Ruff lint configuration
├── requirements.txt           # Pinned runtime dependencies
├── requirements-test.txt      # Test and benchmark dependencies
├── Dockerfile                 # Production Docker instructions (non-root appuser)
├── Dockerfile.test            # Docker instructions for test runner
├── docker-compose.test.yml    # Orchestrates API + test containers on internal network
├── .dockerignore              # Excludes git/caches/notebooks/docs from Docker context
├── Makefile                   # Test and cleanup targets
├── README.md                  # Project documentation
└── test
    ├── conftest.py            # Shared pytest fixtures (payload_without, partial_payload, http_client)
    ├── unit/
    │   ├── test_api_unit.py   # Unit tests using FastAPI TestClient
    │   └── test_utils.py      # Unit tests for HomeFeatureImputer and loader utilities
    ├── integration/
    │   └── test_api_integration.py # Integration tests (including 127 missing-field combinations)
    └── benchmark/
        └── test_api_benchmark.py   # Single & concurrent benchmark tests using pytest-benchmark
```

## Setup Instructions

### Prerequisites

- Docker installed on your system
- Git (for cloning the repository)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd mle-project-challenge-2026
```

### Step 2: Generate Model Artifacts (First Time Only)

Before running the API, you need to generate the model files. This only needs to be done once, or when you want to retrain the model.

**Build the model creation Docker image:**
```bash
docker build -f src/model/Dockerfile -t create-model .
```

**Run the container to generate model artifacts:**
```bash
docker run --rm -v "$(pwd)/src/model:/app/model" create-model
```

This will create `model.pkl` and `model_features.json` in the `src/model/` directory.

### Step 3: Build and Run the API

**Build the API Docker image:**
```bash
docker build -t mle-project-challenge-2026 .
```

**Run the API container:**
```bash
docker run -d -p 8000:8000 --name housing-api mle-project-challenge-2026
```

### Step 4: Access the API

Open your browser and go to `http://127.0.0.1:8000/docs` to view the interactive API documentation.

### Managing the Container

**Stop the container:**
```bash
docker stop housing-api
```

**Start the container again:**
```bash
docker start housing-api
```

**Remove the container:**
```bash
docker rm housing-api
```

**View container logs:**
```bash
docker logs housing-api
```

## Usage

To get predictions from the model, send a POST request to the `/predict` endpoint with the required features in JSON format. The API will return the predicted home price along with any additional metadata.

### Missing Data Handling (Partial Payloads)

The `/predict` endpoint accepts partial payloads where any of the 7 numeric home features (`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `sqft_above`, `sqft_basement`) may be omitted or set to `null`. Only `zipcode` is required (missing or `null` `zipcode` returns HTTP `422`).

Example partial request:
```json
{
  "bedrooms": 3,
  "bathrooms": null,
  "sqft_living": 2000,
  "floors": 2,
  "sqft_above": 1500,
  "sqft_basement": 500,
  "zipcode": "98125"
}
```

How imputation works (`src/utils/imputation.py`):
- **Startup precomputation:** During FastAPI startup (`lifespan` in `src/main.py`), `HomeFeatureImputer` fits a `RobustScaler` and `KNNImputer(n_neighbors=5, weights="distance")` once on the 7 numeric features from `src/data/kc_house_data.csv` (the trained `model.pkl` is not retrained).
- **Why `RobustScaler`:** Scaling by median and IQR prevents high-variance features like `sqft_lot` from dominating Euclidean distances over small-scale features like `bedrooms`, `bathrooms`, and `floors`.
- **Fast path for complete payloads:** When all 7 numeric features are provided, imputation is skipped entirely.
- **Imputing missing fields:** Partial rows are scaled, imputed from the 5 nearest neighbors weighted by inverse distance, and inverse-transformed back to original units. Provided non-missing values are preserved verbatim to avoid floating-point round-trip drift, then joined with `zipcode_demographics.csv` and passed to `model.predict()`.

## Code Quality Improvements

- **Centralized config (`src/utils/config.py`):** Paths and logging are configurable via environment variables (`MODEL_PATH`, `MODEL_FEATURES_PATH`, `DEMOGRAPHICS_PATH`, `HOUSING_DATA_PATH`, `LOG_LEVEL`).
- **Input/output validation (`src/api/endpoints.py`):**
  - Numeric bounds enforced via Pydantic `Field(...)` (`ge=0` for `bedrooms`, `bathrooms`, `floors`, `sqft_above`, `sqft_basement`; `gt=0` for `sqft_living`, `sqft_lot`; `^\d{5}$` pattern for `zipcode`).
  - Typed `HealthResponse` and `PredictionResponse` response models.
- **Error handling:** Unknown `zipcode` values return HTTP `404` instead of crashing; unexpected inference/IO errors log server-side and return HTTP `500` without leaking tracebacks.
- **Logging & monitoring (`src/main.py`):** Structured Python `logging` replaced `print()` calls, and HTTP middleware logs request status/duration while setting an `X-Process-Time` response header.
- **Container & dependency hygiene:**
  - Pinned runtime package versions in `requirements.txt` (including `scikit-learn==1.7.2` for `model.pkl` compatibility).
  - Updated `Dockerfile` to run as non-root `appuser` and removed `uvicorn --reload` (which eliminated a `~44 ms` `StatReload` per-request overhead floor, dropping single-request median latency from `~58 ms` to `~7.6 ms`).
  - Added `.dockerignore` and Ruff configuration in `pyproject.toml`.

## Performance Optimization

Performance work was guided by `cProfile` profiling (200 `predict()` calls: 100 full + 100 partial) and `pytest-benchmark` runs (`make test-benchmark`).

### Optimizations Implemented
1. **Removed `uvicorn --reload` (`Dockerfile`):** Eliminated `StatReload` file-watching/supervision overhead, removing a `~44 ms` per-request floor.
2. **Startup artifact preloading (`src/main.py`, `src/utils/loader.py`):** Loaded `model.pkl`, `model_features.json`, `HomeFeatureImputer`, and `zipcode_demographics.csv` (as an O(1) `dict[str, dict]` via `load_demographics()`) once during FastAPI `lifespan` instead of reading from disk on every request.
3. **Threadpool concurrency (`src/api/endpoints.py`):** Switched `predict` from `async def` to synchronous `def` so FastAPI dispatches requests to its AnyIO worker threadpool rather than serializing CPU/NumPy work on the event loop.
4. **In-memory LRU cache (`src/utils/predictor.py`):** Added `HomePricePredictor` with a per-app `lru_cache(maxsize=1024)` keyed on the normalized 8-field request tuple, skipping demographics lookup, KNN imputation, DataFrame creation, and `model.predict()` on repeat queries.
5. **Imputation fast path (`src/utils/predictor.py`):** Skips `HomeFeatureImputer` completely when all 7 optional home features are present.

### Observed Speedups

**End-to-end HTTP benchmarks (`make test-benchmark`, median latency & OPS):**

| Benchmark | Initial Baseline | After `--reload` Removed | After Preloading + Threadpool + LRU Cache | Speedup (Order of Magnitude) |
|---|---:|---:|---:|---:|
| Single — **full** | `58.23 ms` (`17.2` OPS) | `7.61 ms` (`129.4` OPS) | **`0.85 ms`** (`1,158` OPS) | **68.2×** (`1.83` OOM) |
| Single — **partial** | `60.57 ms` *(first partial baseline)* | `7.94 ms` (`123.4` OPS) | **`0.81 ms`** (`1,221` OPS) | **74.9×** (`1.87` OOM) |
| Concurrent 10 — **full** | `152.89 ms` (`6.5` OPS) | `69.87 ms` (`14.1` OPS) | **`6.66 ms`** (`150.5` OPS) | **22.9×** (`1.36` OOM) |
| Concurrent 10 — **partial** | `162.10 ms` *(first partial baseline)* | `75.97 ms` (`13.2` OPS) | **`6.52 ms`** (`153.7` OPS) | **24.8×** (`1.39` OOM) |

**Server-side `cProfile` (200 `predict()` calls):**
- **Pre-optimization:** `1.478s` (`3,905,701` function calls)
- **Post-optimization (unique cache misses — preloading only):** `0.914s` (`1,505,524` function calls, **1.62×** faster)
- **Post-optimization (repeat queries — LRU cache hits):** `< 0.001s` (`2,601` function calls, **99.93%** fewer calls)

### Potential Future Optimizations & Trade-offs
- **Eliminate per-request `pd.DataFrame` construction:** Assembling a `1 × 33` `numpy.ndarray` from pre-indexed demographic arrays instead of `pd.DataFrame([combined_features])[model_features]` would save ~`0.5–0.8 ms` per uncached request. *Trade-off:* `model.pkl` was fit on a `DataFrame` in `create_model.py`, so passing a raw array triggers scikit-learn's `feature_names_in_` warning unless suppressed around `predict()`.
- **Multi-worker `uvicorn` (`--workers N`):** Running multiple worker processes bypasses Python's GIL for true multi-core parallelism on uncached CPU-bound requests. *Trade-offs:* multiplies memory usage by `N` (each worker loads its own model, demographics, and imputer), isolates the in-memory `lru_cache` per worker (requiring `N` warm-up hits or an external store like Redis), and is often unnecessary when scaling horizontally with 1 worker per container replica.

## Testing

This project uses Docker-based testing to ensure environment consistency between testing and production. All tests run inside Docker containers, eliminating "works on my machine" issues.

### Quick Start

Run unit tests (fast, recommended for development):
```bash
make test-unit
```

Run integration tests (full environment):
```bash
make test-integration
```

Run benchmark tests (performance baseline):
```bash
make test-benchmark
```

Run all tests:
```bash
make test-all
```

### Test Types

**Unit Tests** (`test/unit/`)
- Use FastAPI `TestClient` (with `lifespan` enabled) for in-process testing
- Cover endpoints, validation bounds, error handling (`404`/`422`/`500`), `HomeFeatureImputer`, and `loader` utilities
- Fast execution with coverage reporting (`test-results/coverage/`)

**Integration Tests** (`test/integration/`)
- Test against a real running API container over an isolated Docker bridge network (`expose: 8000`)
- Share `sample_home_features`, `payload_without`, and `http_client` fixtures with benchmarks
- Exercise all 127 non-empty combinations of missing optional properties via `partial_payload`

**Benchmark Tests** (`test/benchmark/`)
- Use `pytest-benchmark` against the running API container (`--benchmark-group-by=func` for independent per-test tables)
- Measure single-request and 10-concurrent-request latency/throughput (OPS) for both full and partial payloads
- Save results to `test-results/benchmark.json`

### Running Tests

#### Unit Tests Only

```bash
make test-unit
```

This command:
- Builds the test Docker image
- Runs only tests in `test/unit/` directory
- Generates coverage reports
- Completes quickly without starting the full API container

#### Integration Tests Only

```bash
make test-integration
```

This command:
- Builds both API and test containers using Docker Compose
- Starts the API container and waits for health check
- Runs tests in `test/integration/` directory
- Automatically stops and removes containers when complete

#### Benchmark Tests Only

```bash
make test-benchmark
```

This command:
- Builds and starts the API container via Docker Compose and waits until healthy
- Runs tests in `test/benchmark/` directory with `pytest-benchmark` (`--no-cov --benchmark-only`)
- Writes JSON benchmark metrics to `test-results/benchmark.json`
- Automatically stops and removes containers when complete

#### All Tests

```bash
make test-all
```

Runs integration, unit, and benchmark tests for comprehensive validation.

### Viewing Reports

After running unit tests, coverage reports are generated in the `test-results/` directory:

**HTML Coverage Report:**
```bash
open test-results/coverage/index.html
```

**Terminal Coverage Summary:**
Coverage is automatically displayed in the terminal after unit test execution.

**Benchmark JSON Report:**
After running benchmark tests, metrics are saved to `test-results/benchmark.json` and printed in a summary table in the terminal.

### Running Specific Tests

Run a specific test file:
```bash
docker run --rm ml-api-test pytest test/unit/test_api_unit.py -v
```

Run a specific test function:
```bash
docker run --rm ml-api-test pytest test/unit/test_api_unit.py::test_predict_endpoint -v
```

Run tests matching a pattern:
```bash
docker run --rm ml-api-test pytest -k "predict" -v
```

### Troubleshooting

**Issue: "Cannot connect to the Docker daemon"**

Solution: Ensure Docker is running on your system.
```bash
docker ps  # Should list running containers without error
```

**Issue: Integration tests fail with connection errors**

Solution: Check if the API container is healthy.
```bash
docker-compose -f docker-compose.test.yml up
# In another terminal:
docker-compose -f docker-compose.test.yml ps
docker-compose -f docker-compose.test.yml logs api
```

**Issue: Tests pass locally but fail in Docker**

Solution: This usually indicates environment differences. Check:
- Model artifacts exist in `model/` directory
- Data files exist in `data/` directory
- All dependencies are listed in `requirements.txt`

**Issue: "Port 8000 already in use" when running `housing-api`**

Solution: Integration and benchmark tests use `expose: 8000` on an internal Compose network and do not bind host port `8000`. If `docker run -p 8000:8000 ...` fails, stop any existing `housing-api` container:
```bash
docker stop housing-api && docker rm housing-api
```

**Issue: Test results not appearing in `test-results/` directory**

Solution: Ensure the directory exists and has proper permissions.
```bash
mkdir -p test-results
chmod 755 test-results
```

**Issue: Tests are very slow**

Solution: Run unit tests only for faster feedback during development.
```bash
make test-unit  # Much faster than integration tests
```

**Issue: "Image not found" errors**

Solution: Build the test image explicitly.
```bash
make test-build
```

### Cleaning Up

Remove test containers and artifacts:
```bash
make clean
```

This removes:
- All Docker containers created by docker-compose.test.yml
- All test result files and coverage reports

### Development Workflow

For rapid development iteration:

1. Make code changes in `src/` or test changes in `test/`
2. Run unit tests: `make test-unit`
3. Fix any issues and repeat
4. Before committing, run full suite: `make test-all`

`docker-compose.test.yml` mounts `test/` read-only into the test container and rebuilds the `api` image when `src/` changes.

## Feedback

We welcome any feedback regarding the project or the interview process. Your insights are valuable to us as we strive to improve the experience for future candidates.