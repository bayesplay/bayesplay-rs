# Regenerates the reference data the tests check against.
#
#   make fixtures            all of them (about 30 minutes; `make -j fixtures` runs them in parallel)
#   make <file>              one fixture, e.g. make rmath/tests/data/log_cdf.csv
#   make test                cargo test --workspace
#
# Requirements:
#   - uv (the Python generators declare their own dependencies: mpmath 1.3.0)
#   - a C++20 compiler and git (Boost.Math, for noncentral_t.csv)
#   - R with the BayesFactor (0.9.12-4.8) and bayesplay (0.9.4) packages
#     (bayesfactor_ttest.csv, unbalanced_ttest.csv; optional for marginals.csv,
#     whose R-bayesplay column is NaN without it), and git (bfvartest)
#
# External sources are cloned at pinned commits under target/fixtures (git-ignored).
#
# Each generator writes into its own directory and is rerun when it (or a
# script it imports) changes. Fixture files are committed, so nothing here runs
# during a normal build or test.

SHELL := /bin/bash
.DELETE_ON_ERROR:

RMATH_DATA := rmath/tests/data
BAYESPLAY_DATA := bayesplay/tests/data
WORK := target/fixtures

UV := PYTHONDONTWRITEBYTECODE=1 uv run --quiet
RSCRIPT := Rscript
CXX ?= c++

# Boost.Math develop: 1.90.0 has impossible left-tail noncentral t values
# (fixed in boostorg/math#1529); see noncentral_t_reference.py.
BOOST_COMMIT := 190821305953153ce97fb5cc9362773dc39ee998
BOOST_DIR := $(WORK)/boost-math
BOOST_HELPER := $(WORK)/noncentral_t_boost

BFVARTEST_COMMIT := 1a8747048069b00313568cd558c1a1e75ce64eb1
BFVARTEST_DIR := $(WORK)/bfvartest

RMATH_FIXTURES := \
	$(RMATH_DATA)/noncentral_t.csv \
	$(RMATH_DATA)/log_cdf.csv \
	$(RMATH_DATA)/densities.csv

BAYESPLAY_FIXTURES := \
	$(BAYESPLAY_DATA)/marginals.csv \
	$(BAYESPLAY_DATA)/random_models.csv \
	$(BAYESPLAY_DATA)/truncated_priors.csv \
	$(BAYESPLAY_DATA)/posterior_predictive.csv \
	$(BAYESPLAY_DATA)/bfvartest_onesd.csv \
	$(BAYESPLAY_DATA)/bfvartest_onesd_reference.csv \
	$(BAYESPLAY_DATA)/bayesfactor_ttest.csv \
	$(BAYESPLAY_DATA)/unbalanced_ttest.csv

.PHONY: fixtures rmath-fixtures bayesplay-fixtures test clean-fixture-sources

fixtures: rmath-fixtures bayesplay-fixtures
rmath-fixtures: $(RMATH_FIXTURES)
bayesplay-fixtures: $(BAYESPLAY_FIXTURES)

test:
	cargo test --workspace

# --- rmath -------------------------------------------------------------------

$(RMATH_DATA)/noncentral_t.csv: $(RMATH_DATA)/noncentral_t_reference.py $(BOOST_HELPER)
	cd $(RMATH_DATA) && $(UV) noncentral_t_reference.py $(abspath $(BOOST_HELPER))

$(RMATH_DATA)/log_cdf.csv: $(RMATH_DATA)/log_cdf_reference.py
	cd $(RMATH_DATA) && $(UV) log_cdf_reference.py

$(RMATH_DATA)/densities.csv: $(RMATH_DATA)/densities_reference.py
	cd $(RMATH_DATA) && $(UV) densities_reference.py

$(BOOST_HELPER): $(RMATH_DATA)/noncentral_t_boost.cpp | $(BOOST_DIR)
	$(CXX) -std=c++20 -O2 -I $(BOOST_DIR)/include $< -o $@

$(BOOST_DIR):
	mkdir -p $(WORK)
	git clone --quiet https://github.com/boostorg/math.git $@
	git -C $@ checkout --quiet $(BOOST_COMMIT)

# --- bayesplay ---------------------------------------------------------------

$(BAYESPLAY_DATA)/marginals.csv: $(BAYESPLAY_DATA)/marginals_reference.py
	cd $(BAYESPLAY_DATA) && $(UV) marginals_reference.py

# Imports marginals_reference.py.
$(BAYESPLAY_DATA)/random_models.csv: $(BAYESPLAY_DATA)/random_models_reference.py \
		$(BAYESPLAY_DATA)/marginals_reference.py
	cd $(BAYESPLAY_DATA) && $(UV) random_models_reference.py

$(BAYESPLAY_DATA)/truncated_priors.csv: $(BAYESPLAY_DATA)/truncated_priors_reference.py
	cd $(BAYESPLAY_DATA) && $(UV) truncated_priors_reference.py

# Imports marginals_reference.py.
$(BAYESPLAY_DATA)/posterior_predictive.csv: $(BAYESPLAY_DATA)/posterior_predictive_reference.py \
		$(BAYESPLAY_DATA)/marginals_reference.py
	cd $(BAYESPLAY_DATA) && $(UV) posterior_predictive_reference.py

$(BAYESPLAY_DATA)/bfvartest_onesd.csv: $(BAYESPLAY_DATA)/bfvartest_onesd.R | $(BFVARTEST_DIR)
	cd $(BAYESPLAY_DATA) && $(RSCRIPT) bfvartest_onesd.R $(abspath $(BFVARTEST_DIR))

# Reads bfvartest_onesd.csv and imports marginals_reference.py.
$(BAYESPLAY_DATA)/bfvartest_onesd_reference.csv: $(BAYESPLAY_DATA)/bfvartest_mpmath.py \
		$(BAYESPLAY_DATA)/bfvartest_onesd.csv $(BAYESPLAY_DATA)/marginals_reference.py
	cd $(BAYESPLAY_DATA) && $(UV) bfvartest_mpmath.py

$(BAYESPLAY_DATA)/bayesfactor_ttest.csv: $(BAYESPLAY_DATA)/bayesfactor_ttest.R
	cd $(BAYESPLAY_DATA) && $(RSCRIPT) bayesfactor_ttest.R

$(BAYESPLAY_DATA)/unbalanced_ttest.csv: $(BAYESPLAY_DATA)/unbalanced_ttest.R
	cd $(BAYESPLAY_DATA) && $(RSCRIPT) unbalanced_ttest.R

$(BFVARTEST_DIR):
	mkdir -p $(WORK)
	git clone --quiet https://github.com/fdabl/bfvartest $@
	git -C $@ checkout --quiet $(BFVARTEST_COMMIT)

# Removes the cloned external sources and the compiled Boost helper (not the fixtures).
clean-fixture-sources:
	rm -rf $(WORK)
