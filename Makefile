.DEFAULT_GOAL := fixtures

IMAGE ?= bayesplay-validation
DATA_DIRS := rmath/tests/data bayesplay/tests/data planning/tests/data

# Forward all requested fixture targets to a single container, including when
# multiple CSV paths are passed to make. Keep docker-fixtures as an alias.
CSV_GOALS := $(filter $(addsuffix /%.csv,$(DATA_DIRS)),$(MAKECMDGOALS))
FIXTURE_GOALS := $(filter fixtures docker-fixtures rmath-fixtures bayesplay-fixtures planning-fixtures $(CSV_GOALS),$(MAKECMDGOALS))
TARGETS ?= $(if $(FIXTURE_GOALS),$(patsubst docker-fixtures,fixtures,$(FIXTURE_GOALS)),fixtures)

.PHONY: fixtures docker-fixtures rmath-fixtures bayesplay-fixtures planning-fixtures $(CSV_GOALS) run-fixtures typecheck test

fixtures docker-fixtures rmath-fixtures bayesplay-fixtures planning-fixtures $(CSV_GOALS): run-fixtures

run-fixtures:
	docker build -f validation/Dockerfile -t "$(IMAGE)" .
	docker run --rm --user "$$(id -u):$$(id -g)" \
		$(foreach dir,$(DATA_DIRS),-v "$(abspath $(dir)):/workspace/$(dir)") \
		"$(IMAGE)" $(TARGETS)

typecheck:
	uv run --locked --project validation/python pyright --warnings

test:
	cargo nextest run
