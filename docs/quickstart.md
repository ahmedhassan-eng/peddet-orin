# Quickstart

This needs a Jetson Orin Nano Super on JetPack 7; JetPack 6 is not supported, as its Python is older than the package's `requires-python` and the board lock pins CUDA 13 wheels. Install these system packages with `sudo apt install python3.12-venv python3-libnvinfer nvidia-l4t-nvpmodel nvidia-l4t-tools`, at the versions the measured board had: `python3.12-venv` 3.12.3 for the venv; from JetPack, `python3-libnvinfer` 10.16.2.10 for TensorRT, and `nvidia-l4t-nvpmodel` and `nvidia-l4t-tools` 39.2.1 for `nvpmodel` and `tegrastats`. The board's `python3-numpy` 1.26.4 equals the numpy pin, so the venv uses it; without it, pip installs the pinned numpy. Run the commands from the repository root:

```sh
git clone https://github.com/ahmedhassan-eng/peddet-orin.git
cd peddet-orin
git checkout v0.1.2
export TORCH_HOME="$PWD/.cache/torch" PIP_CACHE_DIR="$PWD/.cache/pip" XDG_CACHE_HOME="$PWD/.cache/xdg"
export MPLCONFIGDIR="$PWD/.cache/mpl" CUDA_CACHE_PATH="$PWD/.cache/cuda"
python3.12 -m venv .venv --system-site-packages
. .venv/bin/activate
pip install --require-hashes -r constraints/jetson-orin.lock
pip install --no-deps --no-build-isolation -e .
```

The venv uses `--system-site-packages` because TensorRT 10.16.2.10 comes from the JetPack system Python. `constraints/jetson-orin.txt` pins every package that pip installs into the venv, and `constraints/jetson-orin.lock`, made from it by `scripts/lock_hashes.py`, adds the sha256 of every file of each pinned release, so `--require-hashes` installs exactly that set and refuses any other file for them; the system Python's packages, which `--system-site-packages` exposes, are not checked. TensorRT, and numpy, whose system version equals its pin, are used from the system.

The package runs from this source checkout, not from an installed wheel. Its commands find the checkout two levels above the package, or the directory `PDORIN_ROOT` names, and refuse to start anywhere else. `python -m peddet_orin` lists the commands; each is also installed as a script named `peddet-orin-` and the command, with `_` written as `-`, for example `peddet-orin-engine-build`. Set `PDORIN_DEBUG=1` to turn on diagnostic logging and profiling.

Run the tests. `tests/network_guard.py` refuses an internet connection from the test process; it does not guard a subprocess a test starts or direct use of the C-level `_socket` module. On the Jetson, the GPU and TensorRT tests in `tests/test_gpu.py` run too, so the suite takes longer while it builds TensorRT engines. `PDORIN_REQUIRE_GPU=1` makes a GPU or TensorRT test that skips, for want of a CUDA device or TensorRT, fail the run instead:

```sh
PDORIN_REQUIRE_GPU=1 python -m pytest -rs
```

Export the network and build an FP16 engine. This downloads the pretrained weights once, and checks their sha256 before every load:

```sh
python -m peddet_orin.export
python -m peddet_orin.engine_build --precision fp16
```
