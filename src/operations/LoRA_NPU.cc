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
  uint32_t lora_start = 0;
  for(int idx=0; idx<_config.num_lora; idx++){
    int lora_end = lora_start + _lora_batch[idx];
    uint32_t seg_s = std::max<uint32_t>(lora_start, (uint32_t)tout_n_offset);
    uint32_t seg_e = std::min<uint32_t>(lora_end, (uint32_t)tout_n_end);
    if (seg_s < seg_e)
      lora_list.push_back({(uint32_t)idx, seg_s - (uint32_t)tout_n_offset, seg_e - seg_s});
    lora_start = lora_end;
  }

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

  first_addr = get_operand_addr(_INPUT_OPERAND);
  second_addr = get_operand_addr(_INPUT_OPERAND+1); 
  for (uint32_t i = 0; i < _config.num_lora; i++) {
    lora_a_addrs[i] = get_operand_addr(_INPUT_OPERAND + 2 + 2*i); 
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

  const uint32_t core_h = _config.core_config[target_core].core_height;
  const uint32_t core_w = _config.core_config[target_core].core_width;
  const uint32_t batched_lora_size = MAX(1, core_h / lora_rank);
  const uint32_t num_mxu = _config.num_MXU;

  uint32_t lora_a_size = cloop_size * lora_rank * _config.precision;
  uint32_t lora_b_size = mloop_size * lora_rank * _config.precision;
  uint32_t lora_size = lora_a_size + lora_b_size;

  uint32_t C_offset = tout_c_offset;
  uint32_t c_in_loop = C_offset + cloop_size > mapping.total_loop.C ? mapping.total_loop.C - C_offset : cloop_size;
  uint32_t M_offset = tout_m_offset;
  uint32_t m_in_loop = M_offset + mloop_size > mapping.total_loop.M ? mapping.total_loop.M - M_offset : mloop_size;

  const uint32_t c_chunks = ceil_div(c_in_loop, core_w);
  const uint32_t m_chunks = ceil_div(m_in_loop, core_w);

  uint32_t chunk_bytes = 32 * 1024;  // 32ch * 1KB
  const uint32_t interleave_block = chunk_bytes / (lora_rank * _config.precision);
  const uint32_t c_load = std::min(c_in_loop, interleave_block / core_w * core_w);
  const uint32_t c_load_chunks = ceil_div(c_in_loop, c_load);
  const uint32_t m_load = std::min(m_in_loop, interleave_block / core_w * core_w);
  const uint32_t m_load_chunks = ceil_div(m_in_loop, m_load);

  active_lora.clear();
  for (LoRASeg lora : lora_list)
    if (lora.req_cnt > 0) active_lora.push_back(lora);


  // Groups interleaved utilize for MXU
  std::vector<LoRAGroup> groups;
  for (size_t lora_begin = 0; lora_begin < active_lora.size(); lora_begin += batched_lora_size) {
    size_t lora_end = std::min(active_lora.size(), lora_begin + batched_lora_size);
    uint32_t req_begin = active_lora[lora_begin].req_idx;
    uint32_t req_end = active_lora[lora_end - 1].req_idx + active_lora[lora_end - 1].req_cnt;
    groups.push_back({lora_begin, 
                            lora_end, 
                            req_begin, 
                            req_end, 
                            (uint32_t)(groups.size() % num_mxu)}
                      );
  }

  addr_type acc_m = sub_batch * mapping.tile_in_loop.M * _config.precision;
  // addr_type shrink_acc_base = ACCUM_SPAD_BASE + acc_m;
  // addr_type expand_acc_base = ACCUM_SPAD_BASE + 2 * acc_m;
  // addr_type out_acc_base = ACCUM_SPAD_BASE + 3 * acc_m;
  addr_type expand_acc_base = ACCUM_SPAD_BASE;
  addr_type out_acc_base = ACCUM_SPAD_BASE + acc_m;
  addr_type shrink_acc_base = ACCUM_SPAD_BASE + 2 * acc_m;

  for (size_t lora_batch = 0; lora_batch < groups.size(); lora_batch += num_mxu) {
    size_t lora_batch_end = std::min(groups.size(), lora_batch + num_mxu);
    size_t wl_begin = groups[lora_batch].lora_begin;
    size_t wl_end = groups[lora_batch_end - 1].lora_end;

    // Chunked Load : LoRA a 
    for (int c_loop = 0; c_loop < c_load_chunks; c_loop++) {
      int chunk_c_dim = std::min(c_load, c_in_loop - c_loop * c_load);
      for (size_t l = wl_begin; l < wl_end; l++) {
        int Ls = active_lora[l].lora_id;
        addr_type lora_a_sp_addr = weight_sp_base_addr + Ls * lora_size +
                                   c_loop * c_load * lora_rank * _config.precision;
        std::set<addr_type> lora_a_set;
        for (int iter_l = 0; iter_l < chunk_c_dim * lora_rank; iter_l += elems_per_access) {
          uint32_t C = (uint32_t)(c_loop * c_load) + iter_l / lora_rank;
          uint32_t R = iter_l % lora_rank;                              
          std::vector<uint32_t> a_index = {C, R};
          lora_a_set.insert(lora_a_addrs[Ls] + make_address(a_index, _lora_a_shape));
        }
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::MOVIN,
              .dest_addr = lora_a_sp_addr,
              .size = (uint32_t)lora_a_set.size(),
              .src_addrs = std::vector<addr_type>(lora_a_set.begin(), lora_a_set.end()),
              .operand_id = _INPUT_OPERAND + 1,
              .tile_m = mapping.tile_in_loop.M,
              .tile_k = mapping.tile_in_loop.C,
              .tile_N = mapping.tile_out_loop.N}));
      }
    }

    // Load Base output
    for (uint32_t Ns = groups[lora_batch].req_begin; Ns < groups[lora_batch_end - 1].req_end; Ns++) {
      if (tout_n_offset + Ns >= lora_rows) break;
      addr_type base_out_addr = base_wt_out_addr + (Ns * cloop_size) * _config.precision;
      std::set<addr_type> base_out_set;
      for (int Ms = 0; Ms < mloop_size; Ms += elems_per_access) {
        std::vector<uint32_t> base_out_index = {(uint32_t)Ns, (uint32_t)Ms};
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

    // Chunked Load : LoRA b
    for (int m_loop = 0; m_loop < m_load_chunks; m_loop++) {
      int chunk_m_dim = std::min(m_load, m_in_loop - m_loop * m_load);
      for (size_t l = wl_begin; l < wl_end; l++) {
        int Ls = active_lora[l].lora_id;
        addr_type lora_b_sp_addr = weight_sp_base_addr + Ls * lora_size + lora_a_size +
                                   m_loop * m_load * lora_rank * _config.precision;
        std::set<addr_type> lora_b_set;
        for (int iter_l = 0; iter_l < chunk_m_dim * lora_rank; iter_l += elems_per_access) {
          uint32_t M = m_loop * m_load + iter_l / lora_rank;
          uint32_t R = iter_l % lora_rank;
          std::vector<uint32_t> b_index = {M, R};
          lora_b_set.insert(lora_b_addrs[Ls] + make_address(b_index, _lora_b_shape));
        }
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::MOVIN,
              .dest_addr = lora_b_sp_addr,
              .size = (uint32_t)lora_b_set.size(),
              .src_addrs = std::vector<addr_type>(lora_b_set.begin(), lora_b_set.end()),
              .operand_id = _INPUT_OPERAND + 1,
              .tile_m = mapping.tile_in_loop.M,
              .tile_k = mapping.tile_in_loop.C,
              .tile_N = mapping.tile_out_loop.N}));
      }
    }
  }

  /* Compute */
  for (size_t lora_batch = 0; lora_batch < groups.size(); lora_batch += num_mxu) {
    size_t lora_batch_end = std::min(groups.size(), lora_batch + num_mxu);

    // Shrink - OS
    for (int C = 0; C < c_chunks; C++) {
      int SA_clk = std::min(core_w, c_in_loop - C * core_w);
      for (size_t lora_idx = lora_batch; lora_idx < lora_batch_end; lora_idx++) {
        const LoRAGroup& lora_group = groups[lora_idx];
        uint32_t n_req = lora_group.req_end - lora_group.req_begin;
        uint32_t num_loras = lora_group.lora_end - lora_group.lora_begin;

        std::vector<addr_type> srcs;
        for (uint32_t n = lora_group.req_begin; n < lora_group.req_end; n++)
          srcs.push_back(act_sp_base_addr + (n * cloop_size) * _config.precision);
        int c_chunk_idx = C * core_w / c_load;
        for (size_t l = lora_group.lora_begin; l < lora_group.lora_end; l++)
          srcs.push_back(weight_sp_base_addr + active_lora[l].lora_id * lora_size +
                         c_chunk_idx * c_load * lora_rank * _config.precision);
        addr_type shrink_addr = shrink_acc_base + ((C * sub_batch + lora_group.req_begin) * core_h) * _config.precision;

        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::GEMM_OS,
            .dest_addr = shrink_addr,
            .size = ceil_div(n_req * num_loras * lora_rank * _config.precision, _config.dram_req_size),
            .compute_size = (uint32_t)SA_clk,
            .src_addrs = srcs,
            .tile_m = num_loras * lora_rank,
            .tile_k = (uint32_t)SA_clk,
            .tile_n = n_req,
            .mxu_id = (int)lora_group.mxu}));
      }
    }

    for (int Mc = 0; Mc < m_chunks; Mc++) {
      int SA_clk = std::min(core_w, m_in_loop - Mc * core_w);
      for (size_t lora_idx = lora_batch; lora_idx < lora_batch_end; lora_idx++) {
        const LoRAGroup& lora_group = groups[lora_idx];
        uint32_t n_req = lora_group.req_end - lora_group.req_begin;
        uint32_t num_loras = lora_group.lora_end - lora_group.lora_begin;

        // 6. Expand - WS
        std::vector<addr_type> os_srcs;
        for (int Cc = 0; Cc < c_chunks; Cc++)
          os_srcs.push_back(shrink_acc_base + ((Cc * sub_batch + lora_group.req_begin) * core_h) * _config.precision);
        int m_chunk_idx = Mc * core_w / m_load;
        for (size_t l = lora_group.lora_begin; l < lora_group.lora_end; l++)
          os_srcs.push_back(weight_sp_base_addr + active_lora[l].lora_id * lora_size + lora_a_size +
                            m_chunk_idx * m_load * lora_rank * _config.precision);
        addr_type expand_addr = expand_acc_base +
                                (lora_group.req_begin * mapping.tile_in_loop.M + Mc * core_w * n_req) * _config.precision;

        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::GEMM_PRELOAD,
            .dest_addr = expand_addr,
            .size = ceil_div(n_req * SA_clk * _config.precision, _config.dram_req_size),
            .compute_size = (uint32_t)SA_clk,
            .src_addrs = os_srcs,
            .tile_m = (uint32_t)SA_clk,
            .tile_k = num_loras * lora_rank,
            .tile_n = n_req,
            .src_from_accum = true,
            .mxu_id = (int)lora_group.mxu}));

        // LoRA res + Base res
        for (uint32_t req = lora_group.req_begin; req < lora_group.req_end; req++) {
          addr_type base_out_addr = base_wt_out_addr + (req * cloop_size) * _config.precision;
          addr_type out_sp_addr = out_acc_base + (req * mapping.tile_in_loop.M + Mc * core_w) * _config.precision;
          std::vector<addr_type> add_srcs{expand_addr, base_out_addr};
          tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
              .opcode = Opcode::ADD,
              .dest_addr = out_sp_addr,
              .size = ceil_div(SA_clk * _config.precision, _config.dram_req_size),
              .compute_size = SA_clk * _config.precision,
              .src_addrs = add_srcs,
              .tile_m = (uint32_t)SA_clk,
              .tile_k = (uint32_t)lora_rank,
              .tile_n = 1,
              .src_from_accum = true}));
        }
      }
    }
  }

  /* MOVOUT */
  for (size_t lora_batch = 0; lora_batch < groups.size(); lora_batch += num_mxu) {
    size_t lora_batch_end = std::min(groups.size(), lora_batch + num_mxu);
    for (int Mc = 0; Mc < m_chunks; Mc++) {
      int chunk_m_dim = std::min(core_w, m_in_loop - Mc * core_w);
      for (size_t lora_idx = lora_batch; lora_idx < lora_batch_end; lora_idx++) {
        const LoRAGroup& lora_group = groups[lora_idx];
        for (uint32_t req = lora_group.req_begin; req < lora_group.req_end; req++) {
          uint32_t N = tout_n_offset + req;
          if (N >= mapping.total_loop.N) break;
          std::set<addr_type> output_set;
          std::vector<uint32_t> index;
          for (uint32_t M = M_offset + Mc * core_w; M < M_offset + Mc * core_w + chunk_m_dim; M += elems_per_access) {
            if (_output_shape.size() == 3)
              index = {N / _output_shape.at(1), N % _output_shape.at(1), M};
            else
              index = {N, M};
            output_set.insert(output_addr + make_address(index, _output_shape));
          }
          if (output_set.empty()) continue;
          addr_type out_sp_addr = out_acc_base + (req * mapping.tile_in_loop.M + Mc * core_w) * _config.precision;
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
}
