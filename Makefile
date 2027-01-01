.PHONY: test vet build runtime runtime-venv runtime-test runtime-bench test-integration
GOPROXY ?= https://proxy.golang.org,direct
export GOPROXY

VENV := runtime/.venv/.installed

build:
	go build ./...
vet:
	go vet ./...
test:
	go test -race ./...

# The model sidecar. See runtime/README.md.
$(VENV): runtime/pyproject.toml
	cd runtime && (test -d .venv || GIT_CONFIG_GLOBAL=/dev/null uv venv)
	cd runtime && GIT_CONFIG_GLOBAL=/dev/null uv pip install -r pyproject.toml --extra dev
	touch $(VENV)
runtime-venv: $(VENV)
# The sidecar needs a bearer token. If ENGRAM_SIDECAR_TOKEN is not set, it
# is read from .tokens/sidecar, which is made once if missing (ignored by
# git, mode 600, 64 hex characters). `make serve` reads the same file. The
# token is never printed.
SIDECAR_TOKEN_FILE := .tokens/sidecar
$(SIDECAR_TOKEN_FILE): | $(VENV)
	@mkdir -p -m 700 .tokens
	@(umask 077 && runtime/.venv/bin/python -c "import secrets; print(secrets.token_hex(32))" > $@)
	@echo "made $@"
runtime: $(VENV)
	@[ -n "$$ENGRAM_SIDECAR_TOKEN" ] || $(MAKE) --no-print-directory $(SIDECAR_TOKEN_FILE)
	@cd runtime && ENGRAM_SIDECAR_TOKEN="$${ENGRAM_SIDECAR_TOKEN:-$$(cat ../$(SIDECAR_TOKEN_FILE))}" \
		HF_HUB_OFFLINE=1 .venv/bin/python -m engram_runtime
runtime-test: $(VENV)
	cd runtime && .venv/bin/python -m pytest -q
runtime-bench: $(VENV)
	cd runtime && .venv/bin/python bench/ttft.py
# Starts the real sidecar; needs the venv and the model in the local cache.
test-integration: $(VENV)
	go test -tags integration -run RealSidecar -v ./internal/adapters/outbound/sidecar
