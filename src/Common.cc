#include "Common.h"
#include <cstdint>
#include <cmath>

namespace {
  addr_type base_addr{0};
  addr_type kv_base{0};
  addr_type act_base{0};

  uint32_t slice_lower_bits(uint32_t& addr, uint32_t num_bits) {
    uint32_t lbits = addr & ((1 << num_bits) - 1);
    addr >>= num_bits;
    return lbits;
  }
}

uint32_t generate_id() {
  static uint32_t id_counter{0};
  return id_counter++;
}
uint32_t generate_mem_access_id() {
  static uint32_t id_counter{0};
  return id_counter++;
}

addr_type allocate_address(uint32_t size) {
  addr_type result = base_addr;
  int offset = 0;
  if (result % 256 != 0) {
    offset = 256 - (result % 256);
  }
  result += offset;
  assert(result % 256 == 0);
  base_addr += (size + offset);
  return result;
}

template <typename T>
T get_config_value(json config, std::string key) {
  if (config.contains(key)) {
    return config[key];
  } else {
    throw std::runtime_error(fmt::format("Config key {} not found", key));
  }
}

const static std::map<std::string, CoreType> core_type_map = {
  {"systolic_os", CoreType::SYSTOLIC_OS},
  {"systolic_ws", CoreType::SYSTOLIC_WS}
};

const static std::map<std::string, DramType> dram_type_map = {
  {"simple", DramType::SIMPLE},
  {"ramulator", DramType::RAMULATOR1},
  {"ramulator2", DramType::RAMULATOR2}
};

const static std::map<std::string, IcntType> icnt_type_map = {
  {"simple", IcntType::SIMPLE},
  {"booksim2", IcntType::BOOKSIM2}
};

SimulationConfig initialize_config(json config) {
  SimulationConfig parsed_config;

  /* System config*/
  if (config.contains("num_lora")) {
    parsed_config.num_lora = config["num_lora"];
    parsed_config.lora_rank = config["lora_rank"];
    if(config["lora_distribution"] == "uniform"){
      parsed_config.lora_dist = LoRA_Dist::UNIFORM;
    }else if(config["lora_distribution"] == "power"){
      parsed_config.lora_dist = LoRA_Dist::POWER;
    }else{
      parsed_config.lora_dist = LoRA_Dist::ALL2ONE;
    }
  } else {
    parsed_config.num_lora = 0;
    parsed_config.lora_rank = 0;
    parsed_config.lora_dist = LoRA_Dist::NONE;
  }

  /* Core configs */
  parsed_config.num_cores = get_config_value<uint32_t>(config, "num_cores");
  parsed_config.num_MXU = get_config_value<uint32_t>(config, "num_MXU");
  parsed_config.core_config = new struct CoreConfig;
  parsed_config.core_freq = get_config_value<uint32_t>(config, "core_freq");
  parsed_config.core_print_interval = get_config_value<uint32_t>(config, "core_print_interval");
  parsed_config.run_prefill = false;

  /* Core config */
  // std::string core_id = "core_" + std::to_string(i);
  auto core_config = config["core_config"];
  std::string core_type = core_config["core_type"];
  if (core_type_map.contains(core_type)) {
    parsed_config.core_config->core_type = core_type_map.at(core_type);
  } else {
    throw std::runtime_error(fmt::format("Not implemented core type {} ", core_type));
  }
  parsed_config.core_config->core_width = core_config["core_width"];
  parsed_config.core_config->core_height = core_config["core_height"];

  /* Vector configs */
  parsed_config.core_config->vector_process_bit = core_config["vector_process_bit"];
  parsed_config.core_config->add_latency = core_config["add_latency"];
  parsed_config.core_config->mul_latency = core_config["mul_latency"];
  parsed_config.core_config->exp_latency = core_config["exp_latency"];
  parsed_config.core_config->gelu_latency = core_config["gelu_latency"];
  parsed_config.core_config->add_tree_latency = core_config["add_tree_latency"];
  parsed_config.core_config->scalar_sqrt_latency = core_config["scalar_sqrt_latency"];
  parsed_config.core_config->scalar_add_latency = core_config["scalar_add_latency"];
  parsed_config.core_config->scalar_mul_latency = core_config["scalar_mul_latency"];
  parsed_config.core_config->mac_latency = core_config["mac_latency"];
  parsed_config.core_config->div_latency = core_config["div_latency"];

  /* SRAM configs */
  parsed_config.core_config->sram_width = core_config["sram_width"];
  parsed_config.core_config->spad_size = core_config["spad_size"];
  parsed_config.core_config->accum_spad_size = core_config["accum_spad_size"];
  

  /* DRAM config */
  std::string dram_type = get_config_value<std::string>(config, "dram_type");
  if (dram_type_map.contains(dram_type)) {
    parsed_config.dram_type = dram_type_map.at(dram_type);
  } else {
    throw std::runtime_error(fmt::format("Not implemented dram type {} ", dram_type));
  }

  parsed_config.dram_freq = get_config_value<uint32_t>(config, "dram_freq");
  if (config.contains("dram_latency"))
    parsed_config.dram_latency = config["dram_latency"];
  if (config.contains("dram_config_path"))
    parsed_config.dram_config_path = config["dram_config_path"];
  parsed_config.dram_channels = config["dram_channels"];
  if (config.contains("dram_req_size"))
    parsed_config.dram_req_size = config["dram_req_size"];
  if (config.contains("dram_print_interval"))
    parsed_config.dram_print_interval = config["dram_print_interval"];
  if(config.contains("dram_nbl"))
    parsed_config.dram_nbl = config["dram_nbl"];
  if (config.contains("dram_size"))
    parsed_config.dram_size = config["dram_size"];
  else
    parsed_config.dram_size = 0;

  /* Icnt config */
  std::string icnt_type = get_config_value<std::string>(config, "icnt_type");
  if (icnt_type_map.contains(icnt_type)) {
    parsed_config.icnt_type = icnt_type_map.at(icnt_type);
  } else {
    throw std::runtime_error(fmt::format("Not implemented icnt type {} ", icnt_type));
  }

  parsed_config.icnt_freq = get_config_value<uint32_t>(config, "icnt_freq");
  if (config.contains("icnt_latency"))
    parsed_config.icnt_latency = config["icnt_latency"];
  if (config.contains("icnt_config_path"))
    parsed_config.icnt_config_path = config["icnt_config_path"];
  if (config.contains("icnt_print_interval"))
    parsed_config.icnt_print_interval = config["icnt_print_interval"];
  if (config.contains("icnt_injection_ports_per_core"))
    parsed_config.icnt_injection_ports_per_core = config["icnt_injection_ports_per_core"];

  parsed_config.scheduler_type = get_config_value<std::string>(config, "scheduler");
  parsed_config.precision = get_config_value<uint32_t>(config, "precision");
  parsed_config.layout = get_config_value<std::string>(config, "layout");

  if (config.contains("partition")) {
    for (int i=0; i<parsed_config.num_cores; i++) {
      std::string core_partition = "core_" + std::to_string(i);
      uint32_t partition_id = uint32_t(config["partition"][core_partition]);
      parsed_config.partiton_map[partition_id].push_back(i);
      spdlog::info("CPU {}: Partition {}", i, partition_id);
    }
  } else {
    /* Default: all partition 0 */
    for (int i=0; i<parsed_config.num_cores; i++) {
      parsed_config.partiton_map[0].push_back(i);
      spdlog::info("CPU {}: Partition {}", i, 0);
    }
  }
  return parsed_config;
}

uint32_t ceil_div(uint32_t src, uint32_t div) { return (src+div-1)/div; }

std::vector<uint32_t> parse_dims(const std::string &str) {
  std::vector<uint32_t> dims;
  std::string token;
  std::istringstream tokenStream(str);
  while (std::getline(tokenStream, token, ',')) {
      dims.push_back(std::stoi(token));
  }
  return dims;
}

std::string dims_to_string(const std::vector<uint32_t> &dims){
  std::string str;
  for (int i=0; i<dims.size(); i++) {
    str += std::to_string(dims[i]);
    if (i != dims.size()-1) {
      str += ",";
    }
  }
  return str;
}

addr_type get_base_addr(){
  return base_addr;
}


void set_kv_base(addr_type addr){
  base_addr = addr;
  if(addr % 256 != 0){
    base_addr += (256 - base_addr % 256);
  }
  kv_base = base_addr;
}

void set_act_base(addr_type addr){
  base_addr = addr;
  if(addr % 256 != 0){
    base_addr += (256 - base_addr % 256);
  }
  act_base = base_addr;
}

// RoBaRaCoCh
addr_type vec2addr(const SimulationConfig& config, std::vector<uint32_t> vec){
  uint32_t _tx_log2 = log2(config.dram_req_size);
  uint32_t _tx_ch_log2 = log2(config.dram_channels);
  addr_type addr=0;
  uint32_t ch = log2(config.dram_channels / config.num_cores);
  uint32_t col = log2(config.dram_org.addr_vec.back());
  int num_level = config.dram_org.addr_vec.size();

  for(uint32_t i=num_level-2; i>0; i--){
    addr = (addr << uint32_t(log2(config.dram_org.addr_vec[i])));
    addr |= vec[i];
  }
  addr = (addr << col) | vec.back();
  addr = (addr << ch) | (vec[0] & ((1<<ch) - 1 ));
  addr = addr << _tx_log2;

  return addr;
}

// // RoCoBaRaCh
// addr_type vec2addr(const SimulationConfig& config, std::vector<uint32_t> vec){
//   uint32_t _tx_log2 = log2(config.dram_req_size);
//   uint32_t _tx_ch_log2 = log2(config.dram_channels);
//   addr_type addr=0;
//   uint32_t ch = log2(config.dram_channels / config.num_cores);
//   uint32_t col = log2(config.dram_org.addr_vec.back());
//   int num_levels = config.dram_org.addr_vec.size();
//   int row_idx = num_levels - 2;
//   uint32_t row = log2(config.dram_org.addr_vec[row_idx]);

//    addr = (addr << row) | vec[row_idx];
//    addr = (addr << col) | vec.back();
//   for(uint32_t i=num_levels-3; i>0; i--){
//     addr = (addr << uint32_t(log2(config.dram_org.addr_vec[i]))); // bk(4), bg(3), rank(2), pch(1)
//     addr |= vec[i];
//   }
//   addr = (addr << ch) | (vec[0] & ((1<<ch) - 1 ));
//   addr = addr << _tx_log2;

//   return addr;
// }

// RoBaRaCoCh
std::vector<uint32_t> addr2vec(const SimulationConfig& config, addr_type addr, uint32_t ch){
  uint32_t _tx_log2 = log2(config.dram_req_size);
  uint32_t _tx_ch_log2 = ceil(log2(config.dram_channels / config.num_cores));
  uint32_t _addr = (addr >> (_tx_ch_log2 + _tx_log2));
  std::vector<uint32_t> vec(config.dram_org.addr_vec.size());

  vec[0] = ch;
  vec.back() = slice_lower_bits(_addr, log2(config.dram_org.addr_vec.back()));  // col
  for(int i=1; i<config.dram_org.addr_vec.size()-1; i++){
    vec[i] = slice_lower_bits(_addr,  log2(config.dram_org.addr_vec[i])); // pch, rank, bg, bk, row
  }

  return vec;
}

// RoBaRaCoCh
std::vector<uint32_t> addr2vec(const SimulationConfig& config, addr_type addr){
  uint32_t _tx_log2 = log2(config.dram_req_size);
  uint32_t _tx_ch_log2 = ceil(log2(config.dram_channels / config.num_cores));
  uint32_t _addr = (addr >> _tx_log2);
  std::vector<uint32_t> vec(config.dram_org.addr_vec.size());

  vec[0] = slice_lower_bits(_addr, _tx_ch_log2);  // ch
  vec.back() = slice_lower_bits(_addr, log2(config.dram_org.addr_vec.back()));  // col
  for(int i=1; i<config.dram_org.addr_vec.size()-1; i++){
    vec[i] = slice_lower_bits(_addr,  log2(config.dram_org.addr_vec[i])); // pch, rank, bg, bk, row
  }

  return vec;
}

// // RoCoBaRaCh
// std::vector<uint32_t> addr2vec(const SimulationConfig& config, addr_type addr){
//   uint32_t _tx_log2 = log2(config.dram_req_size);
//   uint32_t _tx_ch_log2 = ceil(log2(config.dram_channels / config.num_cores));
//   uint32_t _addr = (addr >> _tx_log2);
//   int num_levels = config.dram_org.addr_vec.size();
//   std::vector<uint32_t> vec(num_levels);
//   int col_idx = num_levels - 1;
//   int row_idx = num_levels - 2;

//   vec[0] = slice_lower_bits(_addr, _tx_ch_log2);  // ch
//   for(int i=1; i<config.dram_org.addr_vec.size()-2; i++){
//     vec[i] = slice_lower_bits(_addr,  log2(config.dram_org.addr_vec[i])); // pch, rank, bg, bk
//   }
//   vec[col_idx] = slice_lower_bits(_addr, log2(config.dram_org.addr_vec[col_idx]));  // col
//   vec[row_idx] = slice_lower_bits(_addr, log2(config.dram_org.addr_vec[row_idx]));  // row

//   return vec;
// }

void finalize_weight_alloc(const SimulationConfig& config, uint32_t addr){
  uint32_t cur_row = get_row(config, addr);
  uint32_t new_addr = vec2addr(config, {0,0,0,0,0,cur_row+1,0});

  set_kv_base(new_addr);
}

void finalize_kv_alloc(const SimulationConfig& config, uint32_t addr){
  uint32_t cur_row = get_row(config, addr);
  uint32_t new_addr = vec2addr(config, {0,0,0,0,0,cur_row+1,0});
  set_act_base(new_addr);
}