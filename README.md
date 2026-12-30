# FastAPI Machine Learning Model Deployment

This project implements a RESTful API using FastAPI to deploy a machine learning model for predicting home prices based on various features. The model is trained on real estate data and can provide predictions based on user input.

## Project Structure

```
mle-project-challenge-2026
├── src
│   ├── main.py                # Entry point for the FastAPI application
│   ├── api
│   │   └── endpoints.py       # API endpoints for predictions
│   ├── model
│   │   ├── model.pkl          # Serialized machine learning model
│   │   └── model_features.json # Features required for predictions
│   ├── data
│   │   ├── kc_house_data.csv  # Training data for the model
│   │   ├── zipcode_demographics.csv # Demographic data for predictions
│   │   └── future_unseen_examples.csv # Examples for testing the API
│   └── utils
│       ├── imputation.py      # Scaled KNN imputer for partial payloads
│       └── loader.py          # Utility functions for loading the model
├── requirements.txt            # Project dependencies
├── Dockerfile                  # Docker instructions for deployment
├── README.md                   # Project documentation
└── test
    ├── conftest.py            # Shared pytest fixtures
    ├── unit/
    │   └── test_api_unit.py   # Unit tests using FastAPI TestClient
    ├── integration/
    │   └── test_api_integration.py # Integration tests against running API
    └── benchmark/
        └── test_api_benchmark.py   # Benchmark tests using pytest-benchmark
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
- Use FastAPI TestClient for in-process testing
- No external dependencies or containers required
- Fast execution (typically under 30 seconds)
- Ideal for rapid development iteration

**Integration Tests** (`test/integration/`)
- Test against a real running API container
- Verify end-to-end functionality via HTTP requests
- Ensure Docker networking and orchestration work correctly
- More comprehensive but slower execution

**Benchmark Tests** (`test/benchmark/`)
- Use `pytest-benchmark` against a real running API container
- Share test inputs (`sample_home_features`) and HTTP client fixtures with integration tests
- Measure single `POST /predict` latency and throughput (OPS)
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

**Issue: "Port 8000 already in use"**

Solution: Stop any running containers or services using port 8000.
```bash
docker-compose -f docker-compose.test.yml down
docker stop housing-api  # If the main API is running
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

The Docker setup mounts source code as volumes, so you don't need to rebuild containers for every change during integration testing.

## Feedback

We welcome any feedback regarding the project or the interview process. Your insights are valuable to us as we strive to improve the experience for future candidates.