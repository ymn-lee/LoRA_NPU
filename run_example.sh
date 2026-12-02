./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU

./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_128x128_c1_simple_noc_tpuv4_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU \
  --lora_NPU

./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_256x256_c1_simple_noc_tpuv6_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU

./build/bin/Simulator \
  --config ./configs/SA_config/systolic_ws_256x256_c1_simple_noc_tpuv6_lora64_r16.json \
  --models_list ./example/llama3-8b.json \
  --mode language \
  --NPU \
  --lora_NPU