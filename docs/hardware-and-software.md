# Hardware and software

The results were measured with this stack. Each run log records the Jetson Linux release string, the power mode (or `UNREADABLE` when it could not be read) and the Python, PyTorch, torchvision, CUDA, TensorRT, ONNX, ONNX Runtime and peddet-orin versions it ran with; the judged runs' logs also record the numpy, Pillow, pycocotools and libjpeg versions. The board and JetPack rows are the author's record, except where a row cites the logs.

| Component | Version |
|---|---|
| Board | Jetson Orin Nano Super by the author's record (the logs' Jetson Linux release string reads `BOARD: generic`), GPU compute capability 8.7 |
| JetPack | 7 by the author's record; Jetson Linux R39 revision 2.1, as the logs' release string records |
| Power mode | `MAXN_SUPER` (mode 2), as every judged benchmark log records |
| CUDA | runtime 13.0, from the PyTorch `cu130` wheels; driver 13.2, as the judged runs' `gpu_check` logs record it |
| TensorRT | 10.16.2.10, from the JetPack system Python |
| Python | 3.12 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| ONNX / ONNX Runtime | 1.23.2 / 1.31.1 |

By the author's record, the board is an NVIDIA Jetson Orin Nano Super Developer Kit, NVIDIA part number 945-13766-0005-000: the Jetson Orin Nano 8 GB module with its heatsink and fan on NVIDIA's reference carrier board, powered by the supply that came with the kit. For the runs it sat, with the module's own fan fitted, in a Yahboom Jetson MINI CUBE NANO case (Yahboom SKU 6000301459), which has one cooling fan. The storage device was a Samsung 990 EVO 2 TB NVMe M.2 SSD under a be quiet! MC1 Pro passive cooler. The room temperature was 22 degrees Celsius; it was not logged. The temperatures in this repository are those of this board in this case. By the author's record, the fan was left in its automatic mode, and its mode and speed were not pinned or modified; the logs record neither.

The judged runs used Pillow 13.0.0, the pinned release; JPEG decoding by Pillow is inside the end-to-end timings, not the engine timings.

CI runs the CPU tests on Ubuntu 24.04 x86_64 with Python 3.11 and 3.12; other Linux systems are not tested. See [Continuous integration](../README.md#continuous-integration) in the README.
