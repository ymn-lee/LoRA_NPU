#include "LoRA.h"

#include "../Model.h"

// LoRA::LoRA(SimulationConfig config, Model* model,
//                onnx::NodeProto& node_proto, uint32_t target_core)
//     : Gemm(config, model, node_proto, target_core) {}

// GemmWS::GemmWS(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, bool has_bias, uint32_t target_core)
//         : GemmWS(config, model, node_proto, target_core) {
//         this->has_bias = has_bias;
// }

LoRA::LoRA(SimulationConfig config, MappingTable& mapping_table,
           std::vector<uint32_t> input_shape,
               std::vector<uint32_t> weight_shape,
               std::vector<uint32_t> output_shape,
               uint32_t target_core)
    : Gemm(config, mapping_table, input_shape, weight_shape, output_shape, target_core) {}

LoRA::LoRA(SimulationConfig config, Model* model, std::string name,
               std::map<std::string, std::string>& attributes, uint32_t target_core)
    : Gemm(config, model, name, attributes, target_core) {
  has_bias = std::stoi(get_attribute("has_bias"));
}

void LoRA::initialize_tiles(MappingTable& mapping_table) {
  _lora_a_shape = _weight_shape;
  _lora_b_shape = parse_dims(get_attribute("lora_b_shape"));
  _lora_batch = parse_dims(get_attribute("lora_batch"));
  
  Mapping::LoopCounts key{.N = _output_shape[_input_shape.size()-2 + Ndim] * _batch_size,
                          .C = _lora_a_shape[Cdim_w],
                          .M = _lora_b_shape[Cdim_w],
                          .S = 1,
                          .R = _lora_a_shape[Mdim],
                          .Q = 1,
                          .P = 1,
                          .target_core = target_core};

  Mapping mapping;
  try {
    mapping = mapping_table.at(key);
  } catch (const std::out_of_range& e) {
    spdlog::error("Key not found: N: {} C: {} M: {} P: {} Q: {} S: {} R: {}",
      key.N, key.C, key.M, key.P, key.Q, key.S, key.R);
    std::exit(EXIT_FAILURE);
  }
  int core_id = -1; // starts from 0
  uint32_t R = mapping.total_loop.R;
  for (uint32_t N = 0; N < mapping.tile_out_loop.N; N++) {
    for (uint32_t M = 0; M < mapping.tile_out_loop.M; M++) {
      for (uint32_t C = 0; C < mapping.tile_out_loop.C; C++) {
      std::unique_ptr<Tile> tile = std::make_unique<Tile>(Tile{
        .status = Tile::Status::INITIALIZED,
        .optype = "Gemm",
        .layer_id = _id,
        .batch = N,
        .Q = 1,
        .P = 1,
        .M = M,
        .C = C,
        .S = 1,
        .R = R,
        .accum = false,
        .core_id = core_id
      });
      _tiles.push_back(std::move(tile));
      initialize_instructions(_tiles.back().get(), mapping);
      if (!_tiles.back().get()->instructions.size())
        _tiles.pop_back();
      }
    }
  }
  float total_flops = key.M / ((float) 1e3) * key.N / ((float) 1e3) * key.C / ((float) 1e3) * 2;
  float bias_flops = key.M / ((float) 1e3) * key.N / ((float) 1e3) / ((float) 1e3);
  if (has_bias) {
    total_flops += bias_flops;
  }
  spdlog::info("[LoRA] Keys K = {}, N = {}, M = {}", key.C, key.N, key.M);
  float total_memory = (key.M * key.C + key.N * key.C + key.N * key.M) * _config.precision / ((float) 1e9);
  float bias_memory = key.M *_config.precision / ((float) 1e9);
  if (has_bias) {
    total_memory += bias_memory;
  }
  spdlog::info("[LoRA]: total {} GFLOPs, {} GB", total_flops, total_memory);
  float theoretical_compute_time = total_flops / _config.max_systolic_flops(target_core);
  float theoretical_mem_time = total_memory / _config.max_dram_bandwidth();
  float theoretical_time = std::max(theoretical_compute_time, theoretical_mem_time);
  spdlog::info("[LoRA]: Theoretical time(ms): {} Compute time: {} Memory time: {}",
               theoretical_time * 1e3, theoretical_compute_time * 1e3, theoretical_mem_time * 1e3);
}

void LoRA::initialize_instructions(Tile* tile, Mapping mapping) {
  int tout_m_offset = tile->M * mapping.tile_in_loop.M;
  int tout_c_offset = tile->C * mapping.tile_in_loop.C;
  int tout_n_offset = tile->batch * mapping.tile_in_loop.N;
  int tout_n_end = tout_n_offset + mapping.tile_in_loop.N;
  std::deque<LoRASeg> lora_list;

  int elems_per_access = _config.dram_req_size / _config.precision;
  int lora_rank = _config.lora_rank;
  std::vector<int> lora_idces;
  std::vector<int> CDF_req(_config.num_lora);
  
  uint32_t lora_start = 0;
  for(int idx=0; idx<_config.num_lora; idx++){
    uint32_t lora_end = lora_start + _lora_batch[idx];
    uint32_t seg_s = std::max<uint32_t>(lora_start, (uint32_t)tout_n_offset);
    uint32_t seg_e = std::min<uint32_t>(lora_end, (uint32_t)tout_n_end);
    if (seg_s < seg_e)
      lora_list.push_back({(uint32_t)idx, seg_s - (uint32_t)tout_n_offset, seg_e - seg_s});
    lora_start = lora_end;
  }

  /* Rows [0, lora_rows) use an adapter; the rest are base-only requests */
  uint32_t lora_rows = 0;
  for (auto cnt : _lora_batch) lora_rows += cnt;

  addr_type act_sp_base_addr = SPAD_BASE;
  addr_type base_wt_out_addr = SPAD_BASE + mapping.tile_in_loop.N *
                                                  mapping.tile_in_loop.C *
                                                  _config.precision;
  addr_type weight_sp_base_addr = base_wt_out_addr + mapping.tile_in_loop.C *
                                                  mapping.tile_in_loop.M *
                                                  _config.precision;

  addr_type first_addr, second_addr, third_addr, output_addr;
  std::vector<addr_type> lora_a_addrs(_config.num_lora), lora_b_addrs(_config.num_lora);

  first_addr = get_operand_addr(_INPUT_OPERAND);    // activation
  second_addr = get_operand_addr(_INPUT_OPERAND+1); // base output
  for (uint32_t i = 0; i < _config.num_lora; i++) {
    lora_a_addrs[i] = get_operand_addr(_INPUT_OPERAND + 2 + 2*i); // LoRA
    lora_b_addrs[i] = get_operand_addr(_INPUT_OPERAND + 3 + 2*i);
  }
  output_addr = get_operand_addr(_OUTPUT_OPERAND);

  int loop_size = _config.core_config[target_core].core_height;
  int cloop_size = mapping.tile_in_loop.C;
  int mloop_size = mapping.tile_in_loop.M;

  // Load Act
  for(int Ns = 0; Ns < mapping.tile_in_loop.N; Ns++){
    if (tout_n_offset + Ns >= lora_rows) break;
    int N_offset = tout_n_offset + Ns;
    addr_type act_sp_addr = act_sp_base_addr + (Ns * cloop_size) * _config.precision;
    std::set<addr_type> input_set;
    for (int C = 0; C < cloop_size; C+=elems_per_access) {
        if (C >= cloop_size) continue;
        std::vector<uint32_t>  act_index = {(uint32_t) Ns, (uint32_t) C};
        input_set.insert(first_addr + make_address(act_index, _input_shape));
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::MOVIN,
          .dest_addr = act_sp_addr,
          .size = (uint32_t)input_set.size(),
          .src_addrs = std::vector<addr_type>(input_set.begin(), input_set.end()),
          .operand_id = _INPUT_OPERAND,
          .tile_m = mapping.tile_in_loop.M,
          .tile_k = mapping.tile_in_loop.C,
          .tile_N = mapping.tile_out_loop.N}));
  }

  // Load LoRA a, b
  for(LoRASeg lora: lora_list){
    if(lora.req_cnt == 0) continue;
    int Ls = lora.lora_id;
    int lora_a_size = cloop_size * lora_rank * _config.precision;
    int lora_b_size = mloop_size * lora_rank * _config.precision;
    int lora_size = lora_a_size + lora_b_size;
    addr_type lora_a_addr = weight_sp_base_addr + Ls * lora_size;
    addr_type lora_b_addr = lora_a_addr + lora_a_size;
    std::set<addr_type> lora_a_set;
    std::set<addr_type> lora_b_set;
    for (int iter_l = 0; iter_l < cloop_size * _config.lora_rank; iter_l+=elems_per_access) {
      uint32_t C = iter_l / _config.lora_rank;
      uint32_t R = iter_l % _config.lora_rank;
      if (C >= cloop_size) continue;
      std::vector<uint32_t>  a_index = {C, R};
      lora_a_set.insert(lora_a_addrs[Ls] + make_address(a_index, _lora_a_shape));
    }
    for (int iter_l = 0; iter_l < mloop_size * _config.lora_rank; iter_l+=elems_per_access) {
      uint32_t M = iter_l / _config.lora_rank;
      uint32_t R = iter_l % _config.lora_rank;
      if (M >= mloop_size) continue;
      std::vector<uint32_t>  b_index = {M, R};
      lora_b_set.insert(lora_b_addrs[Ls] + make_address(b_index, _lora_b_shape));
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::MOVIN,
          .dest_addr = lora_a_addr,
          .size = (uint32_t)lora_a_set.size(),
          .src_addrs = std::vector<addr_type>(lora_a_set.begin(), lora_a_set.end()),
          .operand_id = _INPUT_OPERAND + 1,
          .tile_m = mapping.tile_in_loop.M,
          .tile_k = mapping.tile_in_loop.C,
          .tile_N = mapping.tile_out_loop.N}));
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::MOVIN,
          .dest_addr = lora_b_addr,
          .size = (uint32_t)lora_b_set.size(),
          .src_addrs = std::vector<addr_type>(lora_b_set.begin(), lora_b_set.end()),
          .operand_id = _INPUT_OPERAND + 1,
          .tile_m = mapping.tile_in_loop.M,
          .tile_k = mapping.tile_in_loop.C,
          .tile_N = mapping.tile_out_loop.N}));
  }

  // Load Base output
  for(int Ns = 0; Ns < mapping.tile_in_loop.N; Ns++){
    if (tout_n_offset + Ns >= lora_rows) break;
    int N_offset = tout_n_offset + Ns;
    addr_type base_out_addr = base_wt_out_addr + (Ns * cloop_size) * _config.precision;
    std::set<addr_type> base_out_set;
    for (int M = 0; M < mloop_size; M+=elems_per_access) {
        if (M >= mloop_size) continue;
        std::vector<uint32_t>  base_out_index = {(uint32_t) Ns, (uint32_t) M};
        base_out_set.insert(second_addr + make_address(base_out_index, _output_shape));
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::MOVIN,
          .dest_addr = base_out_addr,
          .size = (uint32_t)base_out_set.size(),
          .src_addrs = std::vector<addr_type>(base_out_set.begin(), base_out_set.end()),
          .operand_id = _INPUT_OPERAND + 2,
          .tile_m = mapping.tile_in_loop.M,
          .tile_k = mapping.tile_in_loop.C,
          .tile_N = mapping.tile_out_loop.N}));
  }

  // Compute
  for(LoRASeg lora: lora_list){
    if(lora.req_cnt == 0) continue;
    int Ls = lora.lora_id;
    int Ns = lora.req_idx;
    // for(int Ns = lora.req_idx; Ns < lora.req_idx+lora.req_cnt; Ns++){
    std::vector<addr_type> act_sp_addrs;
    for (int sub_batch = 0; sub_batch < lora.req_cnt; sub_batch++) {
        addr_type sub_act_sp_addr = act_sp_base_addr + ((Ns + sub_batch) * cloop_size) * _config.precision;
        act_sp_addrs.push_back(sub_act_sp_addr);
    }
    int lora_a_size = cloop_size * lora_rank * _config.precision;
    int lora_b_size = mloop_size * lora_rank * _config.precision;
    int lora_size = lora_a_size + lora_b_size;
    addr_type lora_a_addr = weight_sp_base_addr + Ls * lora_size;
    addr_type lora_b_addr = lora_a_addr + lora_a_size;
    addr_type base_out_addr = base_wt_out_addr + (Ns * cloop_size) * _config.precision;
    addr_type out_sp_addr = ACCUM_SPAD_BASE + (Ns * mapping.tile_in_loop.M) * _config.precision;
    addr_type lora_tmp_addr = ACCUM_SPAD_BASE + (mapping.tile_in_loop.N * mapping.tile_in_loop.M) * _config.precision
                            + (Ns * mapping.tile_in_loop.R) * _config.precision;
    addr_type lora_res_addr = ACCUM_SPAD_BASE + 2 * (mapping.tile_in_loop.N * mapping.tile_in_loop.M) * _config.precision
                            + (Ns * mapping.tile_in_loop.R) * _config.precision;

    // LoRA A
    std::vector<addr_type> src_addrs = act_sp_addrs;
    src_addrs.push_back(lora_a_addr);

    for (int Cs = 0; Cs < mapping.tile_in_loop.C; Cs+= cloop_size){
      int C_offset = tout_c_offset + Cs;
      int c_in_loop = C_offset + cloop_size > mapping.total_loop.C
                      ? mapping.total_loop.C - C_offset
                      : cloop_size;
      for(int c_iter = 0; c_iter < c_in_loop; c_iter+=_config.core_config[target_core].core_height) {
          int c_iter_size = c_in_loop - c_iter > _config.core_config[target_core].core_height ? _config.core_config[target_core].core_height : c_in_loop - c_iter;
          tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::GEMM_PRELOAD,
              .dest_addr = lora_tmp_addr,
              .size = (uint32_t)lora.req_cnt, // LoRA batch = 1
              .compute_size = (uint32_t)lora.req_cnt,
              .src_addrs = src_addrs,
              .tile_m = static_cast<unsigned int>(_config.lora_rank),
              .tile_k = static_cast<unsigned int>(c_iter_size),
              .tile_n = static_cast<unsigned int>(1)}));
      }
    }

    // LoRA B
    for (int Ms = 0; Ms < mapping.tile_in_loop.M; Ms+= mloop_size){
      int M_offset = tout_m_offset + Ms;
      int m_in_loop = M_offset + mloop_size > mapping.total_loop.M
                      ? mapping.total_loop.M - M_offset
                      : mloop_size;
      for(int m_iter = 0; m_iter < m_in_loop; m_iter+=_config.core_config[target_core].core_height) {
          int m_iter_size = m_in_loop - m_iter > _config.core_config[target_core].core_height ? 
                                              _config.core_config[target_core].core_height : m_in_loop - m_iter;
          tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::GEMM_PRELOAD,
              .dest_addr = lora_res_addr,
              .size = (uint32_t)lora.req_cnt,
              .compute_size = (uint32_t)lora.req_cnt,
              .src_addrs =
                  std::vector<addr_type>{lora_tmp_addr, lora_b_addr},
              .tile_m = static_cast<unsigned int>(mloop_size),
              .tile_k = static_cast<unsigned int>(m_iter_size),
              .tile_n = static_cast<unsigned int>(1),
              .src_from_accum = true
            }));

          tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::ADD,
              .dest_addr = out_sp_addr,
              .size = loop_size * loop_size * _config.precision / _config.dram_req_size,
              .compute_size = (uint32_t)loop_size * loop_size * _config.precision,
              .src_addrs =
                  std::vector<addr_type>{lora_res_addr, base_out_addr},
              .tile_m = static_cast<unsigned int>(m_iter_size),
              .tile_k = static_cast<unsigned int>(_config.lora_rank),
              .tile_n = static_cast<unsigned int>(1),
              .src_from_accum = true
            }));
      }
    }
  }

  /* MOVOUT */
  for(LoRASeg lora: lora_list){
    if (lora.req_cnt == 0) continue;
    int Ns = lora.req_idx;
    addr_type out_sp_addr =
            ACCUM_SPAD_BASE +
            (Ns * mapping.tile_in_loop.M) * _config.precision;

    int N_offset = tout_n_offset + Ns;
    std::set<addr_type> output_set;
    std::vector<uint32_t> index;
    for(int sub_batch = 0; sub_batch < lora.req_cnt; sub_batch++){
        uint32_t N = N_offset + sub_batch;
        index = {N, 0};
        output_set.insert(output_addr + make_address(index, _output_shape));
    }

    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        .opcode = Opcode::MOVOUT,
        .dest_addr = out_sp_addr,
        .size = (uint32_t)output_set.size(),
        .src_addrs = std::vector<addr_type>(output_set.begin(), output_set.end()),
        .operand_id = _OUTPUT_OPERAND}));
  }
}