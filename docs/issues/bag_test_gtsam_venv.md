# bag_test cannot import GTSAM from virtual environment

## User report

Running `ros2 run fusion_localizer bag_test.py bag:=$PWD/run_logs/20261208_155604_async_mpc_bench_sd_0p15 out:=maps/mpc_bench_levine_map` on the car fails with `ModuleNotFoundError: No module named 'gtsam'`, although GTSAM is installed in a `.venv`. The traceback references Python 3.12 system library files and the installed ROS console script.

## Data and analysis

The named rosbag was not available for inspection and is not needed to reproduce this import-time failure. No trajectory is produced, so trajectory plots are not applicable. The traceback shows `bag_test` imports `replay`, which imports `pose_graph`, which imports `gtsam`. The ROS-generated console script's interpreter and its Python search path determine whether the virtual environment's GTSAM is visible; activating a virtual environment does not necessarily change the interpreter embedded in an already-generated script. The script shebang and virtual environment configuration on the car have not been checked, so the exact interpreter mismatch remains to be confirmed.

Repository inspection: `rg -n 'gtsam|venv|bag_test' . --glob '!*.lock'` found the import in `fusion_localizer/pose_graph.py` and console entry point in `setup.py`. Inspection of `fusion_localizer/bag_test.py` confirmed it supports module execution via its `__main__` guard. No commands were run on the car and the failure was not independently reproduced.

## Follow-up: bag reader failure

The user ran `python -m fusion_localizer.bag_test` with bag `$HOME/f1tenth_ws/run_logs/hybrid_mppi/20261208_155604_async_mpc_bench_sd_0p15`. GTSAM import succeeded, but execution failed in `read_bag` at `reader.open(...)` with `NameError: name 'reader' is not defined`.

Inspection of `fusion_localizer/replay.py` shows `read_bag` uses `reader` without first creating it. `rg -n 'SequentialReader|read_bag\(' fusion_localizer test` found no `SequentialReader` construction in the repository. The bag was not available locally; no bag analysis or plots were possible.

## Proposed Fixes

Create a `rosbag2_py.SequentialReader` before opening the bag.

## Experiments

`python3 -m py_compile fusion_localizer/replay.py` succeeded. `python3 -m pytest test/test_slam_localizer.py -q` could not run because system Python lacks pytest. `../../venv/bin/python -m pytest test/test_slam_localizer.py -q` was interrupted after two tests produced passing markers; the full suite did not finish. No real bag was available for validation.
