.PHONY: test vet build
GOPROXY ?= https://proxy.golang.org,direct
export GOPROXY

build:
	go build ./...
vet:
	go vet ./...
test:
	go test -race ./...
