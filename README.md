# LoRA_NPU

LoRA_NPU is a cycle-level NPU simulator for multi-LoRA LLM serving, built on [ONNXim](https://github.com/PSAL-POSTECH/ONNXim) with [Ramulator2](https://github.com/CMU-SAFARI/ramulator2) as the DRAM model.

It compares two ways of running LoRA adapters on a systolic-array NPU:

- **Base NPU (`--NPU`)**: each adapter's `A` (shrink) and `B` (expand) matrices run one after another as ordinary weight-stationary GEMMs. This is the baseline.
- **LoRA NPU (`--NPU --lora_NPU`)**: the proposed dataflow.
  - **Shrink:** `P = core_height / rank` adapters are packed side by side into a single weight-stationary tile.
  - **Expand:** runs in output-stationary mode.
  - **Final step:** the partial results are reduced and added to the base-model output.

## Quick Start

```bash
git clone https://github.com/ymn-lee/LoRA_NPU.git
cd LoRA_NPU
./setup.sh
./run_example.sh
```

- `setup.sh` initializes the submodules, installs dependencies with conan, and builds the simulator into `build/bin/Simulator`.
- `run_example.sh` runs four experiments: TPUv4 and TPUv6e, each with Base NPU and LoRA NPU.

## Requirements

### OS Distribution

- Ubuntu 20.04 (recommended)

We have not tested ONNXim on other Linux distributions.

### Python (>= 3.8) Packages

- torch >= 1.10.1
- conan == 1.57.0
- onnxruntime >= 1.10.0
- torchvision >= 0.17.2 (optional: for ONNX graph generation)
- optimum >= 1.19.0 (optional: for ONNX graph generation)

### Other Dependencies

- cmake >= 3.22.1
- gcc >= 10.5.0

## Experimental Setup

| | TPUv4 | TPUv6e |
|---|---|---|
| Config | `configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json` | `configs/SA_config/systolic_ws_256x256_c1_simple_noc_tpuv6_lora64_r16.json` |
| Systolic array | 128 x 128, 8 MXUs | 256 x 256, 4 MXUs |
| Peak compute | 275 TFLOPS | 918 TFLOPS |
| Memory | HBM2, 32 GB | HBM3, 32 GB |
| Memory bandwidth | 1.2 TB/s | 1.6 TB/s |

- **Model:** Llama3-8B (`models/language_models/llama3-8b-tp4.json`)
- **LoRA:** 64 adapters, rank 16, requests spread uniformly across adapters (`lora_distribution: uniform`)
- **Workload:** decode phase. The batch is defined in `example/llama3-8b.json` and `traces/input.csv`.

## Running a Single Experiment

```bash
# Base NPU
./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU

# LoRA NPU
./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU \
  --lora_NPU
```

When a run ends, the simulator prints the execution breakdown in both cycles and microseconds. It converts cycles using `core_freq`, so TPUv4 and TPUv6e can be compared directly.

```
Total     :       179061 cycles      190.490 us
LoRA      :        69389 cycles       73.818 us ( 38.75%)
Attention :         9254 cycles        9.845 us (  5.17%)
Matmul    :        97574 cycles      103.802 us ( 54.49%)
Other     :         2844 cycles        3.026 us (  1.59%)
```

## Configuration Knobs

| Key | Meaning |
|---|---|
| `num_lora` | Number of LoRA adapters |
| `lora_rank` | LoRA rank `r` |
| `lora_distribution` | `uniform`, `power` (Zipf, alpha = 1), or anything else (all requests share one adapter) |
| `num_MXU` | Number of systolic arrays per core |
| `core_width` / `core_height` | Systolic array size |
| `dram_config_path` | Ramulator2 config (`HBM2.yaml`, `HBM3.yaml`, ...) |
| `tensor_parallel_size` (model json) | Tensor-parallel degree |
