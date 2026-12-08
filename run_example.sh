
cd "$(dirname "$0")"
mkdir -p log

SIM=./build/bin/Simulator
MODEL=./example/llama3-8b.json
TPUV4=./configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json
TPUV6E=./configs/SA_config/systolic_ws_256x256_c1_simple_noc_tpuv6_lora64_r16.json

run() {
  local name=$1; shift
  ONNXIM_LOG=/dev/null $SIM "$@" > log/$name.log 2>&1
  echo "$name: exit=$?"
}

run tpuv4_base --config $TPUV4 --models_list $MODEL --mode language --NPU &
run tpuv4_lora --config $TPUV4 --models_list $MODEL --mode language --NPU --lora_NPU &
run tpuv6_base --config $TPUV6E --models_list $MODEL --mode language --NPU &
run tpuv6_lora --config $TPUV6E --models_list $MODEL --mode language --NPU --lora_NPU &
wait
echo "all done. logs: ./log/*.log"