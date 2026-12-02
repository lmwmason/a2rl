#!/usr/bin/env bash
# Fly the teacher in Elodin + Betaflight SITL and save the RGB / gate-detector videos to video/NN-<label>/.
# Usage: tools/record_flight_video.sh LABEL [DETECTOR_WEIGHTS] [AIRFRAME_TOML] [SECONDS]
set -euo pipefail
LABEL=${1:?label, for example teacher-corner-detector}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DETECTOR=$(realpath "${2:-$ROOT/assets/gate-detector.pt}")  # the flight runs from another directory
AIRFRAME=$(realpath "${3:-$ROOT/assets/a2rl-2025-airframe-teacher.toml}")
SECONDS_SIM=${4:-40}
export A2RL_ELODIN_ROOT=${A2RL_ELODIN_ROOT:-$ROOT/../elodin-agp-setup/agp}
SETUP=$(cd "$A2RL_ELODIN_ROOT/.." && pwd)
source "$A2RL_ELODIN_ROOT/.venv/bin/activate"
export ELODIN_ASSETS_DIR=$A2RL_ELODIN_ROOT/assets UV_NO_SYNC=1
export PATH=$SETUP/cli/elodin-x86_64-unknown-linux-gnu:$SETUP/cli/elodin-db-x86_64-unknown-linux-musl:$PATH
WORK=$(mktemp -d)
export A2RL_COURSE=2026-practice A2RL_ELODIN_SECONDS=$SECONDS_SIM A2RL_ELODIN_FLOW_TEACHER=1 A2RL_ELODIN_IN_PROCESS=1
export A2RL_AIRFRAME=$AIRFRAME A2RL_ELODIN_FPV=$WORK/flight.mp4 A2RL_ELODIN_GATE_VIEW=1 A2RL_GATE_DETECTOR=$DETECTOR
export A2RL_ELODIN_DB=$WORK/db/flight
(cd "$A2RL_ELODIN_ROOT" && elodin run "$ROOT/tools/elodin_a2rl.py") || true
python3 "$ROOT/tools/publish_video.py" "$WORK/flight.mp4" "$WORK/flight-stacked.mp4" "$LABEL"
