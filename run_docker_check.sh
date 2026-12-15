#!/bin/sh
set -eu
set -- $(cat /sys/fs/cgroup/cpu.max)
test "$1" = "$2"
test "$(cat /sys/fs/cgroup/memory.max)" = 536870912
test "$(cat /sys/fs/cgroup/memory.swap.max)" = 0
printf 'cpu.max: '; cat /sys/fs/cgroup/cpu.max
printf 'memory.max: '; cat /sys/fs/cgroup/memory.max
printf 'memory.swap.max: '; cat /sys/fs/cgroup/memory.swap.max
python -m unittest -v test_benchmark
python run_all.py --csv /app/input/bot_iot.csv --out /app/output/benchmark --repeats 30
python verify_bot_iot.py --reference /app/reference --candidate /app/output/benchmark
# Publish only aggregate outputs, never individual real-flow predictions.
rm /app/output/benchmark/predictions.csv
printf 'memory.peak: '; cat /sys/fs/cgroup/memory.peak
cat /sys/fs/cgroup/memory.events
test "$(awk '$1=="oom_kill" {print $2}' /sys/fs/cgroup/memory.events)" = 0
printf 'PASS: constrained BoT-IoT benchmark\n'
