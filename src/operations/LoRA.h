#pragma once
#include "Gemm.h"

class LoRA : public Gemm {
 public:
//   GemmWS(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core=0);
//   GemmWS(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, bool has_true, uint32_t target_core=0);
  LoRA(SimulationConfig config, MappingTable& mapping_table,
         std::vector<uint32_t> input_shape, std::vector<uint32_t> weight_shape,
         std::vector<uint32_t> output_shape, uint32_t target_core);
  LoRA(SimulationConfig config, Model* model, std::string name, std::map<std::string, std::string>& attribute, uint32_t target_core);
  virtual void initialize_tiles(MappingTable& mapping_table) override;
  bool has_bias = true;
 protected:
  virtual void initialize_instructions(Tile* tile, Mapping mapping);
  std::vector<uint32_t> _lora_a_shape;
  std::vector<uint32_t> _lora_b_shape;
  std::vector<uint32_t> _lora_batch;
    
  struct LoRASeg{
      uint32_t lora_id;
      uint32_t req_idx;
      uint32_t req_cnt; 
  };
  struct LoRAGroup { 
        size_t lora_begin; 
        size_t lora_end; 
        uint32_t req_begin; 
        uint32_t req_end; 
        uint32_t mxu;
    };
  std::vector<LoRASeg> active_lora;
    
 private:
};
