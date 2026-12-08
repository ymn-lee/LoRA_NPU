#pragma once

#include <robin_hood.h>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <vector>
#include <set>

#include "SimulationConfig.h"
#include "Stat.h"
#include "helper/HelperFunctions.h"
#include "nlohmann/json.hpp"
// #include "onnx/defs/schema.h"
// #include "onnx/onnx-operators_pb.h"
// #include "onnx/onnx_pb.h"

#define SPAD_BASE 0x10000000
#define ACCUM_SPAD_BASE 0x20000000
#define GARBEGE_ADDR 0xFFFFFFFFFFFFFFF
#define KB *1024
#define MB *1024*1024

#define PAGE_SIZE 4096

using json = nlohmann::json;

typedef uint64_t addr_type;
typedef uint64_t cycle_type;



enum class Act_source{
  HBM,
  SPAD,
  CORE
};

enum class Opcode {
  MOVIN,
  MOVOUT,
  RESERVED0,
  RESERVED1,
  PIM_MAC_AB,
  PIM_MAC_SB,
  PIM_MAC_PB,
  PIM_WR_GB,
  PIM_MV_SB,
  PIM_MV_GB,
  PIM_SFM,
  PIM_SET_MODEL,
  PIM_SET_HEAD,
  PIM_BARRIER,
  MOVOUT_POOL,
  GEMM_PRELOAD,
  GEMM,
  GEMM_OS,
  IM2COL,
  RELU,
  SOFTMAX,
  LAYERNORM,
  ADD,
  MUL,
  MAC,
  DIV,
  ADDTREE,
  EXP,
  GELU,
  SWISH,
  BAR
};

typedef struct {
  uint32_t id;
  addr_type dram_address;
  addr_type spad_address;
  uint64_t size;
  Opcode opcode;
  bool pim_cmd = false;
  bool request;
  bool isActivation;
  Act_source act_source;
  uint32_t core_id;
  cycle_type start_cycle;
  cycle_type dram_enter_cycle;
  cycle_type dram_finish_cycle;
  int buffer_id;
} MemoryAccess;

typedef struct {
  std::vector<Opcode> opcodes;                                                                                                                                                                                                                                                   
  std::vector<addr_type> src_addrs;                                                                                                                                                                                                                                                   
  std::vector<addr_type> dest_addrs;                                                                                                                                                                                                                                                
  std::vector<std::vector<addr_type>> dep_addrs;   
} PimAddr;

struct Tile;
typedef struct {
  Opcode opcode;
  std::vector<Opcode> opcodes;
  cycle_type start_cycle;
  cycle_type finish_cycle;
  std::string id;
  bool pim_cmd = false;
  std::vector<std::string> dependent_ids;
  std::string dest_id;
  uint32_t ch;
  
  addr_type dest_addr;
  uint32_t size;          // Used for sram allocation. Multiple of _config.dram_req_size
  uint32_t compute_size;
  std::vector<addr_type> src_addrs;
  std::vector<PimAddr> pim_addrs;

  int spad_id;
  int accum_spad_id;
  uint32_t operand_id  = 0;
  bool isActivation = false;
  Act_source act_source;
  addr_type base_addr;

  uint32_t tile_m;
  uint32_t tile_k;
  uint32_t tile_n;

  uint32_t tile_M;
  uint32_t tile_K;
  uint32_t tile_N;

  bool src_from_accum = false;
  bool zero_init = false;
  bool last_inst = false;
  int mxu_id = -1;
  Tile* my_tile;
  std::string to_string();
  bool is_pim_cmd() {return pim_cmd; }
  
} Instruction;

struct Tile {
  enum class Status {
    INITIALIZED,
    RUNNING,
    FINISH,
    BAR,
    EMPTY,
  };
  Status status = Status::EMPTY;
  std::string optype;
  uint32_t layer_id;
  uint32_t fused_op_id; /* For fused operation */
  uint32_t batch;
  uint32_t Q;
  uint32_t P;
  uint32_t M;
  uint32_t C;
  uint32_t S;
  uint32_t R;

  TileStat stat;
  std::deque<std::unique_ptr<Instruction>> instructions;
  uint32_t live_inst = 0;
  bool accum;
  bool skip;
  int spad_id;
  int accum_spad_id;
  int core_id = -1;
  bool pim_tile = false;
  bool broadcast_Act=false;
  Act_source act_source;
  bool inst_finished = false;
  uint32_t mxu_id = 0;
} ;

uint32_t generate_id();
uint32_t generate_mem_access_id();
addr_type allocate_address(uint32_t size);
addr_type allocate_kv_address(uint32_t size);
SimulationConfig initialize_config(json config);
template <typename... Args>
std::string name_gen(Args... args) {
    std::vector<std::string> strs = {args...};
    assert(!strs.empty());
    std::string ret = "";
    for (auto &str : strs) {
        ret += str + ".";
    }
    ret.resize(ret.size() - 1);
    return ret;
}
uint32_t ceil_div(uint32_t src, uint32_t div);

std::vector<uint32_t> parse_dims(const std::string &str);

std::string dims_to_string(const std::vector<uint32_t> &dims);

addr_type get_base_addr();
void set_kv_base(addr_type addr);
void set_act_base(addr_type addr);
void finalize_weight_alloc(const SimulationConfig& config, uint32_t addr);
void finalize_kv_alloc(const SimulationConfig& config, uint32_t addr);
addr_type vec2addr(const SimulationConfig& config, std::vector<uint32_t> vec);
std::vector<uint32_t> addr2vec(const SimulationConfig& config, addr_type addr, uint32_t ch);
std::vector<uint32_t> addr2vec(const SimulationConfig& config, addr_type addr);
inline uint32_t get_ch(const SimulationConfig& config, addr_type addr)   { return addr2vec(config, addr, 0)[0]; }
inline uint32_t get_pch(const SimulationConfig& config, addr_type addr) { return addr2vec(config, addr, 0)[1]; }
inline uint32_t get_rank(const SimulationConfig& config, addr_type addr){ return addr2vec(config, addr, 0)[2]; }
inline uint32_t get_bg(const SimulationConfig& config, addr_type addr)  { return addr2vec(config, addr, 0)[3]; }
inline uint32_t get_bk(const SimulationConfig& config, addr_type addr)  { return addr2vec(config, addr, 0)[4]; }
inline uint32_t get_row(const SimulationConfig& config, addr_type addr) { return addr2vec(config, addr, 0)[5]; }
inline uint32_t get_col(const SimulationConfig& config, addr_type addr) { return addr2vec(config, addr, 0)[6]; }
