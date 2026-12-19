# Host-side entry point: every target except `image` runs in the Haskell container.
#
#   make build
#   make run MODEL=model-15m ARGS='--temperature 0 --seed 123 "Hi"'
#   make synth MODEL=model-nano MODE=hierarchical
#   tools/container.sh <any command>

MODEL ?= model-260k
MODE  ?= full
ARGS  ?=

CONTAINER := tools/container.sh
IMAGE     := openllm-haskell:local

# model-260k is on by default in openllm.cabal, so switch it off for other models.
FLAGS := $(if $(filter model-260k,$(MODEL)),-f model-260k,-f $(MODEL) -f -model-260k)

.PHONY: image build run test test-full synth shell

image:
	docker build \
		--build-arg PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
		--build-arg USER_UID=$$(id -u) --build-arg USER_GID=$$(id -g) \
		--tag $(IMAGE) .devcontainer

build:
	$(CONTAINER) cabal build exe:openllm $(FLAGS)

run:
	$(CONTAINER) cabal run openllm $(FLAGS) -- $(ARGS)

test:
	$(CONTAINER) make test

test-full:
	$(CONTAINER) make test-full

synth:
	$(CONTAINER) ./synth.sh $(MODEL) $(MODE)

shell:
	$(CONTAINER) bash
