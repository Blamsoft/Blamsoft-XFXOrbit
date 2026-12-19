#!/bin/sh
# Builds and runs the headless checks (tests/harness.cpp plus the module self-tests). Linux x64 only.
# RACK_DIR is an unpacked Rack SDK for lin-x64 (CI downloads it; locally use any 2.6.x SDK).
# LEAK_ONLY=1 creates, processes, saves, loads, and destroys Chain and Sampler.
# SANITIZE=address turns on AddressSanitizer and LeakSanitizer.
# VALGRIND=1 runs the same binary under valgrind (do not combine with SANITIZE).
set -eu
cd "$(dirname "$0")/.."
# nanosvg sizes the document from a nested <svg>, which blanks a Rack panel.
svg_bad=0
for f in res/*.svg; do
	n=$(grep -o '<svg' "$f" | wc -l)
	n=$(echo "$n" | tr -d ' ')
	if [ "$n" -gt 1 ]; then
		echo "nested <svg> in $f ($n)"
		svg_bad=1
	fi
done
if [ "$svg_bad" -ne 0 ]; then
	exit 1
fi
RACK_DIR="$(cd "${RACK_DIR:-Rack-SDK}" && pwd)"
OUT="${OUT:-/tmp/xfx-harness}"
mkdir -p "$OUT"
SAN_FLAGS=""
MATH_FLAGS="-funsafe-math-optimizations"
if [ -n "${SANITIZE:-}" ]; then
	SAN_FLAGS="-fsanitize=$SANITIZE"
	if [ "$SANITIZE" = "thread" ]; then
		MATH_FLAGS=""
	fi
fi
# shellcheck disable=SC2086
g++ -std=c++11 -O1 -pthread -march=nehalem $MATH_FLAGS -fno-strict-aliasing \
  $SAN_FLAGS \
  -DCHAIN_SELF_TEST -DSAMPLER_SELF_TEST \
  -I src -I "$RACK_DIR/include" -I "$RACK_DIR/dep/include" \
  tests/harness.cpp src/*.cpp -L"$RACK_DIR" -lRack -Wl,-rpath,"$RACK_DIR" -o "$OUT/harness"
export CHAIN_PLUGIN_DIR="$PWD"
export SAMPLER_PLUGIN_DIR="$PWD"
if [ -n "${VALGRIND:-}" ]; then
	exec valgrind --leak-check=full --show-leak-kinds=definite \
		--errors-for-leak-kinds=definite --error-exitcode=1 \
		"$OUT/harness"
fi
if [ "${SANITIZE:-}" = "address" ]; then
	export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1:halt_on_error=1}"
	export LSAN_OPTIONS="${LSAN_OPTIONS:-exitcode=1}"
fi
"$OUT/harness"
