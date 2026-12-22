# Builds the whole project: environment, tests, pipeline and report.
#   docker build -t opssat-time-split .
#   docker run --rm -v "$(pwd)/output:/output" opssat-time-split
FROM ubuntu:24.04

RUN apt-get update -y && apt-get install -y curl git xz-utils && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf -L https://install.determinate.systems/nix \
  | sh -s -- install linux --init none --no-confirm \
    --extra-conf "sandbox = false" \
    --extra-conf "extra-substituters = https://rstats-on-nix.cachix.org" \
    --extra-conf "extra-trusted-public-keys = rstats-on-nix.cachix.org-1:vdiiVgocg6WeJrODIqdprZRUrhi1JzhBnXv7aWI6+F0="
ENV PATH="/nix/var/nix/profiles/default/bin:${PATH}"
ENV USER=root

WORKDIR /app

# The environment changes rarely, so it gets its own layer.
COPY flake.nix flake.lock tproject.toml ./
RUN nix develop --accept-flake-config path:/app --command t --version

COPY . .
RUN nix develop --accept-flake-config path:/app --command python -B -m pytest \
 && nix develop --accept-flake-config path:/app --command \
      Rscript -e 'testthat::test_dir("tests/testthat", stop_on_failure = TRUE)' \
 && nix develop --accept-flake-config path:/app --command t run --failfast src/pipeline.t

CMD ["bash", "-c", "cp -r /app/pipeline-output/report/. /output/"]
