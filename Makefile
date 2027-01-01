.PHONY: test vet build runtime runtime-venv runtime-test runtime-bench test-integration serve demo test-e2e tokens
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

# The store. See README.md.
#
# Two bearer tokens, each in a file only you can read, under a directory git
# ignores. The sidecar token is shared by `make runtime` and `make serve`;
# the API token by `make serve` and the engram client commands. A token you
# set yourself (ENGRAM_API_TOKEN, ENGRAM_SIDECAR_TOKEN or their _FILE forms)
# is used instead of the file.
TOKEN_DIR ?= .tokens
API_TOKEN_FILE ?= $(TOKEN_DIR)/api
SIDECAR_TOKEN_FILE ?= $(TOKEN_DIR)/sidecar

$(API_TOKEN_FILE) $(SIDECAR_TOKEN_FILE):
	@mkdir -p $(@D) && chmod 700 $(@D)
	@(umask 077 && openssl rand -hex 32 > $@)
	@echo "wrote a new token to $@"
tokens: $(API_TOKEN_FILE) $(SIDECAR_TOKEN_FILE)

bin/engram: FORCE
	go build -o bin/engram ./cmd/engram
FORCE:

# Serves on ENGRAM_ADDR (default 127.0.0.1:8766) with data in ENGRAM_DATA_DIR
# (default ./data). Start the sidecar first with `make runtime`.
serve: bin/engram tokens
	@if [ -z "$$ENGRAM_API_TOKEN$$ENGRAM_API_TOKEN_FILE" ]; then export ENGRAM_API_TOKEN_FILE=$(API_TOKEN_FILE); fi; \
	if [ -z "$$ENGRAM_SIDECAR_TOKEN$$ENGRAM_SIDECAR_TOKEN_FILE" ]; then export ENGRAM_SIDECAR_TOKEN_FILE=$(SIDECAR_TOKEN_FILE); fi; \
	exec bin/engram serve

# Runs the loop from the README against its own sidecar and server, in a
# temporary data directory, and stops both. Needs the venv and the model in
# the local cache.
demo: bin/engram tokens $(VENV)
	API_TOKEN_FILE=$(API_TOKEN_FILE) SIDECAR_TOKEN_FILE=$(SIDECAR_TOKEN_FILE) sh scripts/demo.sh

# The same loop as a Go test, through the built binary.
test-e2e: $(VENV)
	ENGRAM_E2E=1 go test -count=1 -run EndToEnd -v -timeout 20m ./cmd/engram
