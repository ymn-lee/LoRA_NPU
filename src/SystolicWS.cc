#include "SystolicWS.h"

SystolicWS::SystolicWS(uint32_t id, SimulationConfig config)
    : Core(id, config) {}

void SystolicWS::cycle() {
    /*
  Compute unit
  */
  finish_compute_pipeline();
  /* Checking Vector compute pipeline */
  finish_vector_pipeline();
  /* PIM instruction queue */
  handle_pim_inst_queue();
  /* LD instruction queue */
  handle_ld_inst_queue();
  /* EX instruction queue */
  for(int i=0; i<_config.num_MXU; i++){
    if(!_mxu_inst_queue[i].empty()){
      for(auto ready_inst = _mxu_inst_queue[i].begin(); ready_inst != _mxu_inst_queue[i].end(); ready_inst++){
        if (can_issue_compute(*ready_inst)) { // execution dependecy check
          std::unique_ptr<Instruction> front = std::move(*ready_inst);
          if (front->dest_addr >= ACCUM_SPAD_BASE) {
            if (_acc_spad.check_allocated(front->dest_addr, front->accum_spad_id)) {
              _acc_spad.count_up(front->dest_addr, front->accum_spad_id);
            } else {
              int ret = _acc_spad.prefetch(front->dest_addr, front->accum_spad_id, front->isActivation, front->size, front->zero_init? front->size : 1);
              if (!ret) {
                spdlog::error("Destination allocated: {} Size remain: {}", _acc_spad.check_allocated(front->dest_addr, front->accum_spad_id), _acc_spad.check_remain(front->size, front->accum_spad_id));
                spdlog::error("instruction panic opcode: {:x}, addr: {:x}, size: {} B", (int)front->opcode, front->dest_addr, front->size*_config.dram_req_size);
                _acc_spad.print_all(front->accum_spad_id);
                std::exit(EXIT_FAILURE);
              }
            }
          } else {
            if (_spad.check_allocated(front->dest_addr, front->spad_id)) {
              _spad.count_up(front->dest_addr, front->spad_id);
            } else {
              int ret = _spad.prefetch(front->dest_addr, front->spad_id, front->isActivation, front->size, front->zero_init? front->size : 1);
              if (!ret) {
                spdlog::error("Destination allocated: {} Size remain: {}", _spad.check_allocated(front->dest_addr, front->spad_id), _spad.check_remain(front->size, front->spad_id));
                spdlog::error("instruction panic opcode: {:x}, addr: {:x}, size: {} B", (int)front->opcode, front->dest_addr, front->size*_config.dram_req_size);
                _spad.print_all(front->spad_id);
                std::exit(EXIT_FAILURE);
              }
            }
          }

          if (!_compute_pipeline[i].empty()) {
            /* Preload can be hided */
            uint32_t offset = _compute_pipeline[i].back()->compute_size;
            if (front->opcode == Opcode::GEMM_PRELOAD) {
              auto& prev = _compute_pipeline[i].back();
              // State mul-pre
              offset = MAX(offset, 8);
              offset = MAX(offset, _config.core_config[_id].core_height);
              if(prev->opcode == Opcode::GEMM_OS){
                offset = 0;
              }
              _stat_systolic_preload_issue_count++;
            }else if(front->opcode == Opcode::GEMM_OS){
              auto& prev = _compute_pipeline[i].back();
              // uint32_t drain = prev->compute_size;
              if(prev->opcode != Opcode::GEMM_OS){
                offset += _config.core_config[_id].core_height; // switch WS to OS
              }else{
                offset = MAX(offset, _config.core_config[_id].core_height);
              }
            }
            if (_compute_pipeline[i].back()->start_cycle+offset < _core_cycle) {
              front->start_cycle = _core_cycle;
              _stat_systolic_bubble_cycle += (_core_cycle - _compute_pipeline[i].back()->start_cycle+offset);
            } else{
                front->start_cycle = _compute_pipeline[i].back()->start_cycle+offset;
              }
          } else {
            front->start_cycle = _core_cycle;
            /* Preload weight to systolic array*/
            if (front->opcode == Opcode::GEMM_PRELOAD) {
              /* Weight preload  from buffer latecny + WEight preload latency */
              front->start_cycle += _config.core_config[_id].core_width;
              _stat_systolic_preload_issue_count++;
            }else if(front->opcode == Opcode::GEMM_OS){
              front->start_cycle += _config.lora_rank;
            }else{
              front->start_cycle += _config.core_config[_id].core_width;
            }
          }
          front->finish_cycle = front->start_cycle + get_inst_compute_cycles(front);
          _compute_pipeline[i].push_back(std::move(front));
          _stat_systolic_inst_issue_count++;

          _mxu_inst_queue[i].erase(ready_inst);
          break;
        }
      }
    }
  }

  if(!_vpu_inst_queue.empty()){
    for(auto ready_inst = _vpu_inst_queue.begin(); ready_inst != _vpu_inst_queue.end(); ready_inst++){
      if ( can_issue_compute(*ready_inst)){
        // std::unique_ptr<Instruction> front = std::move(_vpu_inst_queue.front());
        std::unique_ptr<Instruction> front = std::move(*ready_inst);
        if (front->dest_addr >= ACCUM_SPAD_BASE) {
            if (_acc_spad.check_allocated(front->dest_addr, front->accum_spad_id)) {
              _acc_spad.count_up(front->dest_addr, front->accum_spad_id);
            } else {
              int ret = _acc_spad.prefetch(front->dest_addr, front->accum_spad_id, front->isActivation, front->size, front->zero_init? front->size : 1);
              if (!ret) {
                spdlog::error("Destination allocated: {} Size remain: {}", _acc_spad.check_allocated(front->dest_addr, front->accum_spad_id), _acc_spad.check_remain(front->size, front->accum_spad_id));
                spdlog::error("instruction panic opcode: {:x}, addr: {:x}, size: {} B", (int)front->opcode, front->dest_addr, front->size*_config.dram_req_size);
                _acc_spad.print_all(front->accum_spad_id);
                std::exit(EXIT_FAILURE);
              }
            }
          } else {
            if (_spad.check_allocated(front->dest_addr, front->spad_id)) {
              _spad.count_up(front->dest_addr, front->spad_id);
            } else {
              int ret = _spad.prefetch(front->dest_addr, front->spad_id, front->isActivation, front->size, front->zero_init? front->size : 1);
              if (!ret) {
                spdlog::error("Destination allocated: {} Size remain: {}", _spad.check_allocated(front->dest_addr, front->spad_id), _spad.check_remain(front->size, front->spad_id));
                spdlog::error("instruction panic opcode: {:x}, addr: {:x}, size: {} B", (int)front->opcode, front->dest_addr, front->size*_config.dram_req_size);
                _spad.print_all(front->spad_id);
                std::exit(EXIT_FAILURE);
              }
            }
          }
        if(_vector_pipeline.empty()){
          front->start_cycle = _core_cycle;
        }else if(_vector_pipeline.back()->finish_cycle < _core_cycle ){
          front->start_cycle = _core_cycle;
        }else{
          front->start_cycle = _vector_pipeline.back()->finish_cycle ;
        }
        front->finish_cycle = front->start_cycle + get_vector_compute_cycles(front);  // Setting IC as 1 (Might need to modify)
        _vector_pipeline.push(std::move(front));
        _vpu_inst_queue.erase(ready_inst);
        break;
      }
    }
  }
  

  /* ST in struction queue */
  handle_st_inst_queue();

  // xxx will it work well on double buffered code? no.
  bool is_idle = _compute_pipeline.empty() && _vector_pipeline.empty();
  bool is_running = running();
  bool is_compute_busy = false;
  bool is_vector_busy = false;

  for(int i=0; i<_config.num_MXU; i++){
    if (!_compute_pipeline[i].empty() && _compute_pipeline[i].front()->start_cycle <= _core_cycle)
      is_compute_busy = true;
  }
  if (!_vector_pipeline.empty() && _vector_pipeline.front()->start_cycle <= _core_cycle)
    is_vector_busy = true;

  if (is_compute_busy)
    _stat_systolic_active_cycle++;
  if (is_vector_busy)
    _stat_vec_compute_cycle++;

  if (is_compute_busy || is_vector_busy)
    _stat_compute_cycle++;

  if (_request_queue.empty())
    _stat_memory_idle_cycle++;

  if (!is_running)
    _stat_idle_cycle++;

  if(SA_busy != is_compute_busy){
    SA_busy = !SA_busy;
  }
  if(VA_busy != is_vector_busy){
    VA_busy = !VA_busy;
  }

  if(is_compute_busy && !is_SA_busy){
    is_SA_busy = true;
  }
  if(is_vector_busy && !is_VA_busy){
    is_VA_busy = true;
  }

  Core::cycle();
  
}

bool SystolicWS::can_issue_compute(std::unique_ptr<Instruction>& inst) {
  if(Core::can_issue_compute(inst) == false)
    return false;
  if (inst->opcode == Opcode::GEMM || inst->opcode == Opcode::GEMM_PRELOAD) {
    if (_compute_pipeline.size() >= _config.core_config[_id].core_height) {
      return false;
    }
  } else {
    if(!_vector_pipeline.empty()) {
      return false;
    }
  }
  return true;
}

cycle_type SystolicWS::get_inst_compute_cycles(std::unique_ptr<Instruction>& inst) {
  cycle_type latency = _config.core_config[_id].core_height + _config.core_config[_id].core_width - 2 + MAX(inst->compute_size, 4);
  if(inst->opcode == Opcode::GEMM_OS){
    return latency += _config.core_config[_id].core_height; // drain
  }
  return latency;
}

cycle_type SystolicWS::get_vector_compute_cycles(std::unique_ptr<Instruction>& inst) {
  cycle_type vec_op_iter = calculate_vector_op_iterations(inst->compute_size);
  cycle_type add_tree_iter = calculate_add_tree_iterations(inst->compute_size);
  cycle_type add_tree, scalar_ops, vector_ops;
  switch (inst->opcode) {
    case Opcode::LAYERNORM:
      add_tree = 2 * add_tree_iter * _config.core_config[_id].add_tree_latency;
      scalar_ops = 2 * _config.core_config[_id].scalar_mul_latency + _config.core_config[_id].scalar_sqrt_latency;
      // 1 addition, 1 subtraction, 1 division, 2 multiplication.
      vector_ops = vec_op_iter * (2 * _config.core_config[_id].add_latency + 3 * _config.core_config[_id].mul_latency) * inst->tile_m;
      return add_tree + scalar_ops + vector_ops;
    case Opcode::SOFTMAX:
      // 1 add tree, 1 compare tree
      add_tree = 2 * add_tree_iter * _config.core_config[_id].add_tree_latency * inst->tile_m;
      vector_ops =
        vec_op_iter * (_config.core_config[_id].add_latency + _config.core_config[_id].exp_latency + _config.core_config[_id].mul_latency);
      return add_tree + vector_ops;
    case Opcode::ADD:
      return vec_op_iter * _config.core_config[_id].add_latency;
    case Opcode::MUL:
      return vec_op_iter * _config.core_config[_id].mul_latency;
    case Opcode::MAC:
      return vec_op_iter * _config.core_config[_id].mac_latency;
    case Opcode::SWISH: //TODO: Implement SWISH
    case Opcode::GELU:
      return vec_op_iter * _config.core_config[_id].gelu_latency;
    // case Opcode::COMP:
    //   return vec_op_iter * 1;
    case Opcode::ADDTREE:
      return add_tree_iter * _config.core_config[_id].add_tree_latency * inst->tile_m;
    case Opcode::DIV:
      return vec_op_iter * _config.core_config[_id].div_latency;
    case Opcode::EXP:
      return vec_op_iter * _config.core_config[_id].exp_latency;
    
  }
  spdlog::info("not configured operation. {}", inst->id);
  // assert(0);
  return 0;
}

void SystolicWS::print_stats() {
  Core::print_stats();
  spdlog::info("Core [{}] : Systolic Inst Issue Count : {}", _id,
               _stat_systolic_inst_issue_count);
  spdlog::info("Core [{}] : Systolic PRELOAD Issue Count : {}", _id,
               _stat_systolic_preload_issue_count);
}