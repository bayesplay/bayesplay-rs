FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM rocker/r-ver:4.6.1 AS dependencies

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git python3 python3-venv libcurl4-openssl-dev libssl-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY validation/r/DESCRIPTION validation/r/DESCRIPTION
RUN Rscript -e 'options(repos = c(CRAN = "https://packagemanager.posit.co/cran/__linux__/noble/2026-11-17")); install.packages("remotes"); remotes::install_deps("validation/r", dependencies = NA, upgrade = "never"); stopifnot(packageVersion("BayesFactor") == "0.9.12-4.8", packageVersion("bayesplay") == "0.9.4")'

COPY validation/python/pyproject.toml validation/python/uv.lock validation/python/
RUN uv sync --no-cache --locked --project validation/python --python /usr/bin/python3
ENV PATH="/workspace/validation/python/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1

FROM dependencies AS references
WORKDIR /opt/fixture-sources
COPY validation/cpp/noncentral_t_boost.cpp ./
# Boost.Math fix for deep noncentral t tails (boostorg/math#1529).
RUN git init -q boost-math \
    && git -C boost-math fetch --depth 1 https://github.com/boostorg/math.git 190821305953153ce97fb5cc9362773dc39ee998 \
    && git -C boost-math checkout -q FETCH_HEAD \
    && c++ -std=c++20 -O2 -I boost-math/include noncentral_t_boost.cpp -o noncentral_t_boost
RUN git init -q bfvartest \
    && git -C bfvartest fetch --depth 1 https://github.com/fdabl/bfvartest.git 1a8747048069b00313568cd558c1a1e75ce64eb1 \
    && git -C bfvartest checkout -q FETCH_HEAD

FROM dependencies
COPY --from=references /opt/fixture-sources/noncentral_t_boost /usr/local/bin/noncentral_t_boost
COPY --from=references /opt/fixture-sources/bfvartest/R /opt/fixture-sources/bfvartest/R
COPY --from=references /opt/fixture-sources/bfvartest/DESCRIPTION /opt/fixture-sources/bfvartest/DESCRIPTION
COPY validation/Makefile pyrightconfig.json ./
COPY validation/python/*.py validation/python/
COPY validation/python/typings validation/python/typings
COPY validation/r validation/r
RUN mkdir -p bayesplay/tests/data rmath/tests/data planning/tests/data && make typecheck

ENTRYPOINT ["make"]
CMD ["fixtures"]
