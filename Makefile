.PHONY: test-build test-unit test-integration test-benchmark test-all clean help

# Build the test Docker image
test-build:
	docker build -f Dockerfile.test -t ml-api-test .

# Run unit tests only (fast, no Docker Compose)
test-unit: test-build
	docker run --rm \
		-v $(PWD)/test-results:/app/test-results \
		ml-api-test pytest test/unit -v

# Run integration tests with Docker Compose
test-integration:
	docker-compose -f docker-compose.test.yml up --build --abort-on-container-exit --exit-code-from test

# Run benchmark tests against the API container with Docker Compose
test-benchmark:
	docker-compose -f docker-compose.test.yml up --build -d --wait api
	@status=0; \
	docker-compose -f docker-compose.test.yml run --rm --no-deps test \
		pytest test/benchmark -v --no-cov --benchmark-only \
		--benchmark-storage=file://test-results/benchmarks \
		--benchmark-json=test-results/benchmark.json \
		|| status=$$?; \
	docker-compose -f docker-compose.test.yml down; \
	exit $$status

# Run all tests (unit + integration + benchmark)
test-all: test-build
	@echo "Running integration tests..."
	docker-compose -f docker-compose.test.yml up --build --abort-on-container-exit --exit-code-from test
	@echo "Running unit tests..."
	docker run --rm \
		-v $(PWD)/test-results:/app/test-results \
		ml-api-test pytest test/unit -v
	@echo "Running benchmark tests..."
	$(MAKE) test-benchmark

# Clean up containers and test artifacts
clean:
	docker-compose -f docker-compose.test.yml down -v
	rm -rf test-results/*

# Display help information
help:
	@echo "Docker-Based Testing Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  test-build        - Build the test Docker image"
	@echo "  test-unit         - Run unit tests only (fast)"
	@echo "  test-integration  - Run integration tests with Docker Compose"
	@echo "  test-benchmark    - Run benchmark tests with Docker Compose"
	@echo "  test-all          - Run all tests (unit + integration + benchmark)"
	@echo "  clean             - Remove containers and test artifacts"
	@echo "  help              - Display this help message"
	@echo ""
	@echo "Examples:"
	@echo "  make test-unit              # Quick unit tests"
	@echo "  make test-integration       # Full integration tests"
	@echo "  make test-benchmark         # Performance benchmarks (saves JSON report)"
	@echo "  make test-all               # Complete test suite"
	@echo "  make clean                  # Clean up after tests"
