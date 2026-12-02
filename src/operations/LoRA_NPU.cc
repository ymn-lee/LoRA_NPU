#include "LoRA_NPU.h"

#include "../Model.h"


void LoRA_NPU::initialize_instructions(Tile* tile, Mapping mapping) {
  int tout_m_offset = tile->M * mapping.tile_in_loop.M;
  int tout_c_offset = tile->C * mapping.tile_in_loop.C;
  int tout_n_offset = tile->batch * mapping.tile_in_loop.N;
  int tout_n_end = tout_n_offset + mapping.tile_in_loop.N;
  std::deque<LoRASeg> lora_list;
  int sub_batch = mapping.tile_in_loop.N;

  int elems_per_access = _config.dram_req_size / _config.precision;
  int lora_rank = _config.lora_rank;
  std::vector<int> lora_idces;
  std::vector<int> CDF_req(_config.num_lora);
  uint32_t lora_start = tout_n_offset;
  for(int idx=0; idx<_config.num_lora; idx++){
    int lora_end = lora_start + _lora_batch[idx];
    if(lora_start <= tout_n_end && tout_n_offset < lora_end){
      lora_list.push_back({(uint32_t)idx,
                              lora_start,
                              _lora_batch[idx]});
    }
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
      uint32_t R = iter_l / cloop_size;
      uint32_t C = iter_l % cloop_size;
      if (C >= cloop_size) continue;
      std::vector<uint32_t>  a_index = {R, C};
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

  /* Compute */
  const int core_h = _config.core_config[target_core].core_height;
  const uint32_t batched_lora_size = MAX(1, core_h / lora_rank);

  int lora_a_size = cloop_size * lora_rank * _config.precision;
  int lora_b_size = mloop_size * lora_rank * _config.precision;
  int lora_size = lora_a_size + lora_b_size;

  std::vector<LoRASeg> active_lora;
  for (LoRASeg lora : lora_list)
    if (lora.req_cnt > 0) active_lora.push_back(lora);

  int C_offset = tout_c_offset;
  int c_in_loop = C_offset + cloop_size > mapping.total_loop.C ? mapping.total_loop.C - C_offset : cloop_size;
  int M_offset = tout_m_offset;
  int m_in_loop = M_offset + mloop_size > mapping.total_loop.M ? mapping.total_loop.M - M_offset : mloop_size;

  for (size_t lora_begin = 0; lora_begin < active_lora.size(); lora_begin += batched_lora_size) {
    size_t lora_end = std::min(active_lora.size(), lora_begin + batched_lora_size);
    uint32_t candidate_loras = lora_end - lora_begin;
    uint32_t req_begin = active_lora[lora_begin].req_idx;
    uint32_t req_end = active_lora[lora_end - 1].req_idx + active_lora[lora_end - 1].req_cnt;
    uint32_t n_req = req_end - req_begin;

    std::vector<addr_type> act_addrs, a_addrs, b_addrs;
    for (uint32_t n = req_begin; n < req_end; n++)
      act_addrs.push_back(act_sp_base_addr + (n * cloop_size) * _config.precision);

    for (size_t l = lora_begin; l < lora_end; l++) {
      addr_type a = weight_sp_base_addr + active_lora[l].lora_id * lora_size;
      a_addrs.push_back(a);
      b_addrs.push_back(a + lora_a_size);
    }
    addr_type lora_tmp_addr = ACCUM_SPAD_BASE + (req_begin * _config.lora_rank) * _config.precision;

    // Shrink - WS
    for(int c_iter = 0; c_iter < c_in_loop; c_iter+=core_h) {
      int c_iter_size = c_in_loop - c_iter > core_h ? core_h : c_in_loop - c_iter;                
      std::vector<addr_type> srcs = act_addrs;
      srcs.insert(srcs.end(), a_addrs.begin(), a_addrs.end());
      tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::GEMM_PRELOAD,
          .dest_addr = lora_tmp_addr,
          .size = n_req,
          .compute_size = n_req,                      
          .src_addrs = srcs,
          .tile_m = candidate_loras * lora_rank,                 
          .tile_k = static_cast<unsigned int>(c_iter_size),
          .tile_n = n_req}));
    }
  
    // Expand - OS
    for (uint32_t req = req_begin; req < req_end; req += core_h) {
      uint32_t in_flight_reqs = std::min((uint32_t)core_h, req_end - req);
      std::vector<addr_type> base_addrs;
      for (uint32_t n = req; n < req + in_flight_reqs; n++)
        base_addrs.push_back(base_wt_out_addr + (n * cloop_size) * _config.precision);
      for (int m = 0; m < m_in_loop; m += core_h) {
        int m_size = std::min(core_h, m_in_loop - m);
        addr_type out_sp_addr = ACCUM_SPAD_BASE + (sub_batch * mapping.tile_in_loop.M * _config.precision) +
                              (req * mapping.tile_in_loop.M + m) * _config.precision;
        addr_type os_partial_addr = ACCUM_SPAD_BASE + (2 * sub_batch * mapping.tile_in_loop.M * _config.precision) +
                              (req * mapping.tile_in_loop.M + m) * _config.precision;

        // GEMM_OS
        std::vector<addr_type> os_srcs{lora_tmp_addr};
        os_srcs.insert(os_srcs.end(), b_addrs.begin(), b_addrs.end());
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::GEMM_OS,
            .dest_addr = os_partial_addr,
            .size = candidate_loras * lora_rank,
            .compute_size = candidate_loras * lora_rank,
            .src_addrs = os_srcs,
            .tile_m = static_cast<unsigned int>(m_size),
            .tile_k = static_cast<unsigned int>(lora_rank),
            .tile_n = in_flight_reqs,
            .src_from_accum = true}));

        // reduce LoRA_dim & base output
        std::vector<addr_type> add_srcs{os_partial_addr};
        add_srcs.insert(add_srcs.end(), base_addrs.begin(), base_addrs.end());
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::ADD,
            .dest_addr = out_sp_addr,
            .size = in_flight_reqs,
            .compute_size = candidate_loras * lora_rank * m_size * _config.precision, // reduce할 부분합 bytes
            .src_addrs = add_srcs,
            .tile_m = static_cast<unsigned int>(m_size),
            .tile_k = static_cast<unsigned int>(lora_rank),
            .tile_n = in_flight_reqs,
            .src_from_accum = true}));

      }
    }
  }

  /* MOVOUT */
  for (size_t lora_begin = 0; lora_begin < active_lora.size(); lora_begin += batched_lora_size) {
    if (lora_begin % batched_lora_size != 0) continue;
    size_t lora_end = std::min(active_lora.size(), lora_begin + batched_lora_size);
    uint32_t req_begin = active_lora[lora_begin].req_idx;
    uint32_t req_end = active_lora[lora_end - 1].req_idx + active_lora[lora_end - 1].req_cnt;

    for (uint32_t req = req_begin; req < req_end; req += core_h) {
      uint32_t in_flight_reqs = std::min((uint32_t)core_h, req_end - req);
      for (int m = 0; m < m_in_loop; m += core_h) {
        int m_size = std::min(core_h, m_in_loop - m);
        addr_type out_sp_addr = ACCUM_SPAD_BASE + (sub_batch * mapping.tile_in_loop.M * _config.precision) + 
                              (req * mapping.tile_in_loop.M + m) * _config.precision;
        std::set<addr_type> output_set;
        for (uint32_t iter_n = 0; iter_n < in_flight_reqs; iter_n++) {
          uint32_t N = tout_n_offset + req + iter_n;
          if (N >= mapping.total_loop.N) break;
          std::vector<uint32_t> index;
          for (uint32_t M = M_offset + m; M < M_offset + m + m_size; M += elems_per_access) {
            if (_output_shape.size() == 3)
              index = {N / _output_shape.at(1), N % _output_shape.at(1), M};
            else
              index = {N, M};
            output_set.insert(output_addr + make_address(index, _output_shape));
          }
        }
        if (output_set.empty()) continue;
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::MOVOUT,
              .dest_addr = out_sp_addr,
              .size = (uint32_t)output_set.size(),
              .src_addrs = std::vector<addr_type>(output_set.begin(), output_set.end()),
              .operand_id = _OUTPUT_OPERAND}));
      }
    }
  }
}
