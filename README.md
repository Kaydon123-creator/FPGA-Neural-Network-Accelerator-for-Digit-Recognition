<div align="center">

# FPGA Neural Network Accelerator for Digit Recognition

**An 8-bit neural network that reads handwritten digits, running in hardware on a PYNQ-Z2 FPGA.**

![Python](https://img.shields.io/badge/Python-NumPy-3776AB?logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-Vitis%20HLS-00599C?logo=cplusplus&logoColor=white)
![VHDL](https://img.shields.io/badge/VHDL-RTL-8A2BE2)
![Board](https://img.shields.io/badge/board-PYNQ--Z2%20(Zynq--7020)-ED1C24?logo=amd&logoColor=white)
![Accuracy](https://img.shields.io/badge/MNIST%20accuracy-97.62%25-2ea44f)
![Bit-exact](https://img.shields.io/badge/bit--exact%20vs%20NumPy-10%2C000%2F10%2C000-2ea44f)

<img src="docs/images/predictions.png" alt="MNIST digits classified by the accelerator" width="900">

</div>

---

## In 30 seconds

1. A small neural network (**784 → 64 → 10**) is **trained in Python** on the MNIST handwritten digits.
2. It is **quantized to 8-bit integers**, so the FPGA only needs cheap integer multipliers.
3. A **matrix-multiplication accelerator** written in **C++ (Vitis HLS)** runs both layers on the FPGA:
   it takes **one new input every clock cycle** and does **64 multiply-accumulates in parallel**.
4. The building block of that datapath, a **pipelined MAC unit**, is also hand-written in **VHDL**.
5. The ARM CPU of the board drives the accelerator from **Python (PYNQ)** through an AXI DMA.
6. Two **self-checking testbenches** prove the hardware matches the NumPy model **bit for bit**.

| Result | Value | How it was obtained |
|---|---|---|
| Test accuracy (int8) | **97.62 %** (float32: 97.61 %) | `make quantize`, 10,000 MNIST test images |
| Hardware vs NumPy | **10,000 / 10,000 images bit-exact** | `make csim` (C++ testbench) |
| VHDL MAC vs NumPy | **256 / 256 dot products exact** | `make vhdl`, real MNIST pixels and weights |
| Throughput of the MAC datapath | **1 input / clock cycle** | 200,704 terms in 200,706 cycles (VHDL sim) |
| Compute time per image | **≈ 1,700 cycles ≈ 17 µs** @ 100 MHz | loop trip counts (784 + 784 + 64 + 10) |
| Speedup vs the ARM CPU | run it on the board | `sudo python3 pynq/benchmark.py` |

---

## How it works

### The system

```mermaid
flowchart LR
    subgraph PS["ARM Cortex-A9 (Linux + PYNQ)"]
        PY["pynq/digit_accel.py"]
    end
    DDR[("DDR memory")]
    subgraph PL["FPGA fabric @ 100 MHz"]
        DMA["AXI DMA"]
        ACC["HLS_accel<br/>784 → 64 → 10<br/>int8 network"]
    end

    PY -- "AXI-Lite: num_images, start" --> ACC
    PY -- "start transfers" --> DMA
    DDR -- "pixels (uint8)" --> DMA
    DMA -- "AXI-Stream 8 bit<br/>1 pixel / cycle" --> ACC
    ACC -- "AXI-Stream 32 bit<br/>10 scores / image" --> DMA
    DMA -- "scores (int32)" --> DDR
```

Python puts the images in memory, the DMA streams them to the accelerator, and the
10 scores of each image come back the same way. The predicted digit is the highest score.

### The network

| Layer | Operation | Size | Data types |
|---|---|---|---|
| Input | 28 × 28 image, flattened | 784 | `uint8` pixels (0..255) |
| Hidden | `h = clamp((x · W1 + b1) >> 12, 0, 255)` | 784 × 64 | `int8` weights, `int32` sums, `uint8` outputs |
| Output | `scores = h · W2 + b2` | 64 × 10 | `int8` weights, `int32` scores |

`clamp(… , 0, 255)` is the ReLU, and `>> 12` rescales the 32-bit sum back to 8 bits with a
simple bit shift instead of a multiplier. Each layer is just a **matrix-vector product**,
so the same hardware block computes both.

<img src="docs/images/hidden_neurons.png" alt="int8 weights of the 64 hidden neurons" width="900">

### The datapath: one input per clock cycle

```text
cycle:      1        2        3       ...     784
pixel:     x[0]     x[1]     x[2]     ...    x[783]      <- one new pixel every cycle (II = 1)
            │        │        │                │
            ▼        ▼        ▼                ▼
        ┌────────────────────────────────────────────┐
        │  64 MAC lanes in parallel:                 │
        │    acc[j] += x[i] * W1[i][j]   j = 0..63   │   W1 split in 64 ROMs, one per lane
        └────────────────────────────────────────────┘
                              │ after 784 cycles
                              ▼
            ReLU + >>12  →  64 hidden values  →  same scheme, 10 lanes  →  10 scores
```

In C++ the whole layer is a few lines ([`hls/accel.cpp`](hls/accel.cpp)):

```cpp
for (int i = 0; i < IN; ++i) {         // one input value per clock cycle
#pragma HLS PIPELINE II=1
    for (int j = 0; j < OUT; ++j) {    // all neurons at the same time
#pragma HLS UNROLL
        acc[j] += x[i] * w[i][j];
    }
}
```

The VHDL version of one lane ([`vhdl/mac_pipeline.vhd`](vhdl/mac_pipeline.vhd)) is a
two-stage pipeline: **multiply**, then **accumulate**. A new dot product can start right
behind the previous one, with no empty cycles.

### Verification: the hardware must match NumPy bit for bit

Because everything is integer arithmetic, there is exactly one correct answer.
[`python/reference.py`](python/reference.py) is the golden model, and both testbenches compare against it:

```mermaid
flowchart LR
    REF["python/reference.py<br/>(NumPy golden model)"] --> VEC["build/vectors/<br/>images + expected results"]
    VEC --> TB1["hls/tb_accel.cpp<br/>10,000 images, all 10 scores"]
    VEC --> TB2["vhdl/tb_mac_pipeline.vhd<br/>256 dot products"]
    TB1 --> R1["PASS / FAIL"]
    TB2 --> R2["PASS / FAIL"]
```

```text
$ make csim
Images checked     : 10000
Bit-exact vs NumPy : 10000 / 10000
Accuracy           : 97.62 %
PASS

$ make vhdl
** Note: PASS: 256 dot products match the NumPy reference
```

<img src="docs/images/confusion_matrix.png" alt="Confusion matrix on the 10,000 test images" width="480">

---

## Explore the code

Suggested reading order, from the math to the board:

| # | File | What you will find |
|---|---|---|
| 1 | [`python/train.py`](python/train.py) | The network and its training, in plain NumPy (no framework) |
| 2 | [`python/quantize.py`](python/quantize.py) | Float → int8 conversion, generates [`hls/weights.h`](hls/weights.h) |
| 3 | [`python/reference.py`](python/reference.py) | The 10-line integer model the hardware must match |
| 4 | [`hls/accel.cpp`](hls/accel.cpp) | **The accelerator**: dense layer, ReLU, AXI-Stream interface |
| 5 | [`hls/tb_accel.cpp`](hls/tb_accel.cpp) | Self-checking testbench on the 10,000 test images |
| 6 | [`vhdl/mac_pipeline.vhd`](vhdl/mac_pipeline.vhd) | Hand-written pipelined MAC unit + [its testbench](vhdl/tb_mac_pipeline.vhd) |
| 7 | [`vivado/build.tcl`](vivado/build.tcl) | From HLS IP to bitstream (Zynq + DMA + accelerator) |
| 8 | [`pynq/digit_accel.py`](pynq/digit_accel.py) | Python driver on the board, about 50 lines |
| 9 | [`pynq/benchmark.py`](pynq/benchmark.py) | FPGA vs ARM CPU: correctness and speed |

```text
.
├── python/          training, quantization, golden model, test vectors, figures
├── model/           the trained int8 network (ready to use)
├── hls/             C++ accelerator, testbench, Vitis HLS config, generated weights
├── vhdl/            pipelined MAC unit and its self-checking testbench
├── vivado/          block design + bitstream build script
├── pynq/            driver and benchmark that run on the board
├── docs/images/     figures of this README
└── Makefile         every step, in order (`make help`)
```

---

## Run it yourself

### 1. On any computer (no FPGA tools needed)

```bash
pip install -r python/requirements.txt
make train       # ~15 s, downloads MNIST, float accuracy ~97.6 %
make quantize    # int8 model + hls/weights.h
make vectors     # test vectors for the testbenches
make vhdl        # VHDL testbench (needs the free simulator nvc: brew/apt install nvc)
```

The trained model is already in [`model/`](model/), so `make train` and `make quantize` are optional.

### 2. With AMD Vitis / Vivado 2025.2

```bash
source <Vitis install>/settings64.sh
make csim        # C++ testbench with g++ (after make vectors), < 1 s
make hls         # C simulation, synthesis, IP packaging     -> build/hls/
make cosim       # RTL co-simulation on the first 100 images (optional, slow)
make bitstream   # Vivado: block design, implementation      -> pynq/overlay/
```

### 3. On the PYNQ-Z2 board

Copy the repository (with `pynq/overlay/digit_accel.bit` and `.hwh`) to the board, then:

```bash
sudo python3 pynq/benchmark.py
```

```python
from digit_accel import DigitAccelerator
accel = DigitAccelerator()
accel.predict(images)          # images: (N, 784) uint8  ->  N digits
```

---

## Design choices

- **Integers only.** Raw pixels are already 8-bit, weights are `int8`, sums are `int32`.
  Quantization costs no accuracy here (97.61 % → 97.62 %) and makes bit-exact verification possible.
- **Power-of-two rescaling.** The hidden layer is brought back to 8 bits with `>> 12`; the shift is
  chosen automatically on held-out training images, never on the test set.
- **Weights stored on chip.** The 51 KB of weights live in FPGA ROMs: only the pixels travel over the
  DMA, and `W1` is split into 64 banks so each MAC lane reads its own weight every cycle.
- **Batching.** One call can classify many images (`num_images` register): the DMA overhead is paid once.
- **Same interface as a classic HLS matrix-multiply IP.** `HLS_accel`, `INPUT_STREAM`, `OUTPUT_STREAM`
  and `CONTROL_BUS` keep the standard AXI DMA block design ([`vivado/block_design.tcl`](vivado/block_design.tcl)) unchanged.

## Tools

Python 3 + NumPy · Vitis HLS / Vivado 2025.2 · nvc (VHDL-2008) · PYNQ · PYNQ-Z2 board (Zynq XC7Z020)
