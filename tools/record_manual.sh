#!/usr/bin/env bash
# record: guided recording of a hand-driven car run into a rosbag2 MCAP file.
#
# Made for calibration and localization data (IMU, wheel odometry, LiDAR, particle
# filter pose). It checks that the car is publishing, records a still phase, the drive
# and a second still phase, then verifies what was recorded.
#
# Runs go to ~/f1tenth_ws/run_logs/manual/<date>_<label>/ with bag/ (MCAP), record.log
# and info.txt: the same naming as the runs recorded by the MPPI car_launch.py.
#
# For testing against fake publishers, RECORD_ROS_DOMAIN_ID=<id> selects another ROS
# domain and RECORD_RUN_LOGS=<dir> another output folder.
set -eo pipefail

usage() {
    cat <<'HELP'
Usage: record [LABEL] [--still SECONDS] [--duration SECONDS] [--check] [--force] [-- TOPIC...]

Record a hand-driven run for calibration and localization work.

  LABEL          Name of the run (default: fusion_calib). Letters, digits, _ . - only.
  --still N      Seconds the car stands still before and after the drive (default: 10).
                 The gyro bias is measured in these phases. 0 skips them.
  --duration N   End the drive after N seconds instead of waiting for Enter.
  --check        Only check that the car is publishing; record nothing.
  --force        Record even if a required topic is missing.
  -- TOPIC...    Extra topics to record.

Before: start bringup (it includes the particle filter and Foxglove) and give the
particle filter an initial pose. Drive with the joystick as usual.

Steps: 1) car still   2) drive, stop, press Enter   3) car still.
Ctrl+C at any time ends the recording cleanly.

Runs are saved to ~/f1tenth_ws/run_logs/manual/<date>_<label>/.
HELP
}

label=fusion_calib
still=10
duration=""
check_only=false
force=false
extra_topics=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --check) check_only=true ;;
        --force) force=true ;;
        --still|--duration)
            if [[ $# -lt 2 ]]; then echo "Missing value for $1" >&2; exit 2; fi
            if [[ ! "$2" =~ ^[0-9]+$ ]]; then
                echo "$1 needs a whole number of seconds, got: $2" >&2; exit 2
            fi
            if [[ "$1" == --still ]]; then still="$2"; else duration="$2"; fi
            shift ;;
        --) shift; extra_topics=("$@"); break ;;
        -*) echo "Unknown option: $1. Run record --help." >&2; exit 2 ;;
        *)
            if [[ ! "$1" =~ ^[A-Za-z0-9_.-]+$ ]]; then
                echo "A label may only contain letters, digits, _ . - (got: $1)" >&2; exit 2
            fi
            label="$1" ;;
    esac
    shift
done
for topic in "${extra_topics[@]}"; do
    if [[ "$topic" != /* ]]; then echo "Topic names start with /: $topic" >&2; exit 2; fi
done
if ! $check_only && [[ -z "$duration" && ! -t 0 ]]; then
    echo "No terminal to wait for Enter on: give --duration SECONDS." >&2; exit 2
fi

source "$HOME/f1tenth_ws/simenv.sh" car >/dev/null
if [[ -n "${RECORD_ROS_DOMAIN_ID:-}" ]]; then export ROS_DOMAIN_ID="$RECORD_ROS_DOMAIN_ID"; fi
root="${RECORD_RUN_LOGS:-$HOME/f1tenth_ws/run_logs/manual}"

# The run is only useful for calibration with these three.
required_topics=(/scan /odom /sensors/imu/raw)
topics=(
    /scan /odom /sensors/core /sensors/imu/raw /sensors/imu
    /sensors/servo_position_command /commands/servo/position /commands/motor/speed
    /ackermann_cmd /drive /teleop /joy
    /pf/pose/odom /pf/viz/inferred_pose
    /tf /tf_static /map /rosout
    "${extra_topics[@]}"
)

# ---------------------------------------------------------------- is the car publishing?
preflight=$(cat <<'PY'
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan

# topic: (message type, lowest acceptable rate [Hz], required for the recording)
TOPICS = {
    '/scan': (LaserScan, 12.0, True),
    '/odom': (Odometry, 40.0, True),
    '/sensors/imu/raw': (Imu, 40.0, True),
    '/pf/pose/odom': (Odometry, 10.0, False),
}
window = float(sys.argv[1])

rclpy.init()
node = Node('record_preflight')
arrivals = {topic: [] for topic in TOPICS}
speeds = []


def listener(topic):
    def on_message(message):
        arrivals[topic].append(time.monotonic())
        if topic == '/odom':
            speeds.append(abs(message.twist.twist.linear.x))
    return on_message


for topic, (message_type, _, _) in TOPICS.items():
    node.create_subscription(message_type, topic, listener(topic), 50)
end = time.monotonic() + window
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
node.destroy_node()
rclpy.shutdown()

missing_required = False
for topic, (_, lowest, required) in TOPICS.items():
    times = arrivals[topic]
    rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 else 0.0
    if rate >= lowest:
        status = 'ok'
    elif not required:
        status = 'not running'
    else:
        status = 'MISSING' if not times else f'TOO SLOW (need at least {lowest:.0f} Hz)'
        missing_required = True
    print(f'  {topic:<18} {rate:5.1f} Hz  {status}')

if missing_required:
    print('A required topic is missing: is bringup running?')
if len(arrivals['/pf/pose/odom']) <= 2:
    print('No particle filter pose: fine for calibration, but this run cannot be used to')
    print('compare against the particle filter.')
if speeds and max(speeds[-10:]) > 0.05:
    print(f'The car is moving ({max(speeds[-10:]):.2f} m/s): stop it before the still phase.')
sys.exit(1 if missing_required else 0)
PY
)

echo "Checking that the car is publishing (5 s) ..."
if ! python3 -c "$preflight" 5; then
    if ! $force; then
        echo "Not recording. Fix the above, or use --force to record anyway." >&2
        exit 1
    fi
fi
if $check_only; then exit 0; fi

# ---------------------------------------------------------------- recorder
run="$root/$(date +%Y%m%d_%H%M%S)_$label"
mkdir -p "$run"
log="$run/record.log"
recorder=""
interrupted=false

stop_recorder() {
    # SIGINT makes rosbag2 flush and close the MCAP file and write metadata.yaml.
    if [[ -z "$recorder" ]]; then return 0; fi
    local pid="$recorder" attempt
    recorder=""
    if kill -0 "$pid" 2>/dev/null; then
        kill -INT "$pid" 2>/dev/null || true
        for (( attempt = 0; attempt < 100; attempt++ )); do
            if ! kill -0 "$pid" 2>/dev/null; then break; fi
            sleep 0.2 || true
        done
        if kill -0 "$pid" 2>/dev/null; then
            echo "The recorder did not close in 20 s: ending it." >&2
            kill -TERM "$pid" 2>/dev/null || true
            sleep 2 || true
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    wait "$pid" 2>/dev/null || true
}

recorder_stopped_unexpectedly() {
    echo >&2
    echo "The recorder stopped unexpectedly. Last lines of $log:" >&2
    tail -n 15 "$log" >&2 || true
    exit 1
}

trap stop_recorder EXIT
trap 'interrupted=true' INT
trap 'exit 129' HUP
trap 'exit 143' TERM

# Own session: Ctrl+C in this terminal reaches only this script, which then closes the
# recorder cleanly. A background command of a script starts with SIGINT ignored, so the
# default is restored for the recorder.
PYTHONUNBUFFERED=1 setsid env --default-signal=INT,QUIT \
    ros2 bag record -s mcap -o "$run/bag" --topics "${topics[@]}" > "$log" 2>&1 &
recorder=$!

echo "Starting the recorder ..."
deadline=$((SECONDS + 25))
while :; do
    if ! kill -0 "$recorder" 2>/dev/null; then recorder_stopped_unexpectedly; fi
    waiting_for=()
    for topic in "${required_topics[@]}"; do
        if ! grep -q "Subscribed to topic '$topic'" "$log"; then waiting_for+=("$topic"); fi
    done
    if [[ ${#waiting_for[@]} -eq 0 ]]; then break; fi
    if $interrupted; then exit 130; fi
    if [[ $SECONDS -ge $deadline ]]; then
        if $force; then echo "Recording without: ${waiting_for[*]}"; break; fi
        echo "The recorder did not find: ${waiting_for[*]} (see $log)" >&2
        exit 1
    fi
    sleep 0.5 || true
done
echo "Recording to $run"
echo

# ---------------------------------------------------------------- the three phases
countdown() {   # countdown SECONDS TEXT
    local remaining
    for (( remaining = $1; remaining > 0; remaining-- )); do
        if $interrupted; then break; fi
        printf '\r%s %2d s ' "$2" "$remaining"
        sleep 1 || true
    done
    printf '\r%s done \n' "$2"
}

ended_by=enter
if [[ $still -gt 0 ]]; then
    countdown "$still" "[1/3] Keep the car still, hands off:"
fi

drive_start=$SECONDS
if ! $interrupted; then
    cat <<'TEXT'
[2/3] Drive now with the joystick:
        straight, left turns, right turns, a few figure-eights,
        then up and down the corridor at different speeds (2-3 minutes).
TEXT
    while ! $interrupted; do
        if ! kill -0 "$recorder" 2>/dev/null; then recorder_stopped_unexpectedly; fi
        elapsed=$((SECONDS - drive_start))
        if [[ -n "$duration" ]]; then
            if [[ $elapsed -ge $duration ]]; then ended_by=duration; break; fi
            printf '\r      driving %02d:%02d of %02d:%02d ' \
                $((elapsed / 60)) $((elapsed % 60)) $((duration / 60)) $((duration % 60))
            sleep 1 || true
        else
            printf '\r      recording %02d:%02d - stop the car, then press Enter ' \
                $((elapsed / 60)) $((elapsed % 60))
            if read -r -t 1 _; then
                break
            else
                status=$?
                # above 128: one second passed or Ctrl+C; otherwise the input ended
                if [[ $status -le 128 ]]; then break; fi
            fi
        fi
    done
    echo
fi
drive_seconds=$((SECONDS - drive_start))

if [[ $still -gt 0 ]] && ! $interrupted; then
    countdown "$still" "[3/3] Keep the car still again:"
fi
if $interrupted; then ended_by=ctrl-c; echo; echo "Interrupted: closing the recording."; fi

stop_recorder
{
    echo "label: $label"
    echo "run: $(basename "$run")"
    echo "still_seconds: $still"
    echo "drive_seconds: $drive_seconds"
    echo "ended_by: $ended_by"
    echo "topics: ${topics[*]}"
} > "$run/info.txt"

# ---------------------------------------------------------------- what was recorded?
if [[ ! -f "$run/bag/metadata.yaml" ]]; then
    echo "The recording was not closed properly (no metadata.yaml). Repair it with:" >&2
    echo "  ros2 bag reindex $run/bag" >&2
    exit 1
fi

summary=$(cat <<'PY'
import sys

import yaml

# topic: lowest acceptable average rate [Hz]
EXPECTED = (('/scan', 12.0), ('/odom', 40.0), ('/sensors/imu/raw', 40.0),
            ('/pf/pose/odom', 10.0))
with open(sys.argv[1]) as stream:
    info = yaml.safe_load(stream)['rosbag2_bagfile_information']
seconds = info['duration']['nanoseconds'] * 1e-9
counts = {entry['topic_metadata']['name']: entry['message_count']
          for entry in info['topics_with_message_count']}
print(f'Recorded {int(seconds // 60)} min {seconds % 60:02.0f} s, '
      f'{info["message_count"]} messages')
problems = 0
for topic, lowest in EXPECTED:
    count = counts.get(topic, 0)
    rate = count / seconds if seconds > 0 else 0.0
    if rate >= lowest:
        status = 'ok'
    elif topic == '/pf/pose/odom':
        status = 'not recorded (particle filter was not running)'
    else:
        status = f'LOW: expected at least {lowest:.0f} Hz'
        problems += 1
    print(f'  {topic:<18} {count:6d} messages  {rate:5.1f} Hz  {status}')
sys.exit(1 if problems else 0)
PY
)

echo
result=ok
python3 -c "$summary" "$run/bag/metadata.yaml" || result=incomplete
echo "Saved: $run ($(du -sh "$run" | cut -f1))"
if [[ $result != ok ]]; then
    echo "Some topics are missing or slow: this run may not be usable for calibration." >&2
    exit 1
fi
