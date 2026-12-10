# Installed as /workspace/Makefile in the validation image.
.DEFAULT_GOAL := fixtures
.DELETE_ON_ERROR:

PY_DIR := /workspace/validation/python
R_DIR := /workspace/validation/r
RMATH_DATA := rmath/tests/data
BAYESPLAY_DATA := bayesplay/tests/data
PLANNING_DATA := planning/tests/data

RMATH_FIXTURES := $(addprefix $(RMATH_DATA)/,noncentral_t.csv log_cdf.csv densities.csv)
BAYESPLAY_FIXTURES := $(addprefix $(BAYESPLAY_DATA)/,marginals.csv random_models.csv \
	truncated_priors.csv posterior_predictive.csv bfvartest_onesd.csv \
	bfvartest_onesd_reference.csv bayesfactor_ttest.csv unbalanced_ttest.csv)
PLANNING_FIXTURES := $(PLANNING_DATA)/bfda_planning.csv

# Regenerate requested files even when mounted CSVs are newer than the image.
.PHONY: fixtures rmath-fixtures bayesplay-fixtures planning-fixtures \
	$(RMATH_FIXTURES) $(BAYESPLAY_FIXTURES) $(PLANNING_FIXTURES)
fixtures: rmath-fixtures bayesplay-fixtures planning-fixtures
rmath-fixtures: $(RMATH_FIXTURES)
bayesplay-fixtures: $(BAYESPLAY_FIXTURES)
planning-fixtures: $(PLANNING_FIXTURES)

.PHONY: typecheck
typecheck:
	pyright --warnings

$(RMATH_DATA)/noncentral_t.csv:
	cd $(@D) && python $(PY_DIR)/noncentral_t_reference.py /usr/local/bin/noncentral_t_boost

$(RMATH_DATA)/log_cdf.csv $(RMATH_DATA)/densities.csv \
$(BAYESPLAY_DATA)/marginals.csv $(BAYESPLAY_DATA)/random_models.csv \
$(BAYESPLAY_DATA)/truncated_priors.csv $(BAYESPLAY_DATA)/posterior_predictive.csv:
	cd $(@D) && python $(PY_DIR)/$(basename $(@F))_reference.py

$(BAYESPLAY_DATA)/bfvartest_onesd.csv:
	cd $(@D) && Rscript $(R_DIR)/bfvartest_onesd.R /opt/fixture-sources/bfvartest

$(BAYESPLAY_DATA)/bfvartest_onesd_reference.csv: $(BAYESPLAY_DATA)/bfvartest_onesd.csv
	cd $(@D) && python $(PY_DIR)/bfvartest_mpmath.py

$(BAYESPLAY_DATA)/bayesfactor_ttest.csv $(BAYESPLAY_DATA)/unbalanced_ttest.csv:
	cd $(@D) && Rscript $(R_DIR)/$(basename $(@F)).R

$(PLANNING_DATA)/bfda_planning.csv:
	cd $(@D) && Rscript $(R_DIR)/bfda_planning.R
