#include "Core.h"
#include "Common.h"
#include "SystolicWS.h"
#include "SystolicOS.h"

#include "helper/HelperFunctions.h"

std::unique_ptr<Core> Core::create(uint32_t id, SimulationConfig config) {
  if (config.core_config[id].core_type == CoreType::SYSTOLIC_WS) {
    return std::make_unique<SystolicWS>(id, config);
  } else if (config.core_config[id].core_type == CoreType::SYSTOLIC_OS) {
    return std::make_unique<SystolicOS>(id, config);
  } else {
      spdlog::error("[Configuration] Invalid core type...!");
    exit(EXIT_FAILURE);
  }
  
}

Core::Core(uint32_t id, SimulationConfig config)
    : _id(id),
      _config(config),
      _core_cycle(0),
      _stat_idle_cycle(0),
      _stat_memory_idle_cycle(0),
      _stat_vec_compute_cycle(0),
      _stat_matmul_cycle(0),
      _spad(Sram(config, _core_cycle, false, id)),
      _acc_spad(Sram(config, _core_cycle, true, id)) {
  _waiting_write_reqs = 0;
  _running_layer = -1;
  _ex_inst_queue.resize(config.num_MXU);
  _mxu_inst_queue.resize(config.num_MXU);
  _compute_pipeline.resize(config.num_MXU);
  _request_pim_queue.resize(config.dram_channels);
  _n_ch = _config.dram_channels;
}

bool Core::can_issue(bool is_accum_tile) {
  bool result = true;
  if(_tiles.size()==0){
    return result;
  }else{
    result = result && _tiles.size() < 2;
    if(!is_SA_busy || _tiles[0]->pim_tile){
      result = false;
    }
    return result;
  }
}

void Core::issue(std::unique_ptr<Tile> op) {
  op->stat = {.start_cycle = _core_cycle,
             .cycles = 0,
             .compute_cycles = 0,
             .memory_stall = 0,
             .sram_reads = 0,
             .sram_writes = 0};
  int spad_id = 0;
  int acc_spad_id = 0;

  if (_tiles.size() == 1) {
    spad_id = _tiles[0]->spad_id;
    acc_spad_id = _tiles[0]->accum_spad_id;
  }

  if(!op->broadcast_Act){
    op->act_source = Act_source::HBM;
  }else if(_tiles.size() == 1 && _tiles[0]->batch == op->batch){
    op->act_source = Act_source::SPAD;
  }else{
    op->act_source = Act_source::CORE;
  }
  for(auto& inst : op->instructions){
    inst->act_source = op->act_source;
  }

  /* Double buffer */
  spad_id = (spad_id + 1) % 2;
  _spad.flush(spad_id);
  
  if (!op->accum || !(_current_layer_id == op->layer_id && _current_fused_op_id == op->fused_op_id)) {
    /* Accumeulate tile uses same acc spad buffer */
    acc_spad_id = (acc_spad_id + 1) % 2;
    _acc_spad.flush(acc_spad_id);
  }
  _current_layer_id = op->layer_id;
  _current_fused_op_id = op->fused_op_id;

  op->spad_id = spad_id;
  op->accum_spad_id = acc_spad_id;
  op->status = Tile::Status::RUNNING;
  if (op->skip) {
    op->status = Tile::Status::FINISH;
    _finished_tiles.push(std::move(op));
    return;
  }
  if (_running_layer != op->layer_id) {
    _running_layer = op->layer_id;
  }
  _tiles.push_back(std::move(op));
}

std::unique_ptr<Tile> Core::pop_finished_tile() {
  std::unique_ptr<Tile> result = std::make_unique<Tile>(Tile{});
  result->status = Tile::Status::EMPTY;
  if (_finished_tiles.size() > 0) {
    result = std::move(_finished_tiles.front());
    _finished_tiles.pop();
  }
  return result;
}

void Core::cycle() {
  _core_cycle++;

  _spad.cycle();
  _acc_spad.cycle();
  // for(int m=0; m<_config.num_MXU; m++){
  for (int tile_iter = 0; tile_iter < _tiles.size(); tile_iter++) {
    if (_tiles.empty()) break;   
      int i = (tile_iter + tile_rr) % _tiles.size();

      if(_tiles[i]->instructions.empty()) 
        continue;

      std::unique_ptr<Instruction>& inst = _tiles[i]->instructions.front();
      inst->my_tile = _tiles[i].get();

      inst->spad_id = _tiles[i]->spad_id;
      inst->accum_spad_id = _tiles[i]->accum_spad_id;
      Sram *buffer;
      int buffer_id;
      if (inst->dest_addr >= ACCUM_SPAD_BASE) {
        buffer = &_acc_spad;
        buffer_id = _tiles[i]->accum_spad_id;
      } else {
        buffer = &_spad;
        buffer_id = _tiles[i]->spad_id;
      }
      bool issued = false;

      if( inst->is_pim_cmd()){
          inst->my_tile->live_inst++;
          _pim_inst_queue.push(std::move(inst));
          issued = true;
      } else if (inst->opcode == Opcode::MOVIN) {
        /*LD inst queue */
        if (inst->size == 0) {
          spdlog::error("[Core {}] MVIN issue addr: {:x}, size: {:x}", _id, inst->dest_addr, inst->size);
        }
        if (!buffer->check_allocated(inst->dest_addr, buffer_id) &&
            buffer->check_remain(inst->size, buffer_id)) {
          inst->my_tile->live_inst++;
          _ld_inst_queue.push(std::move(inst));
          issued = true;
        } else {
          /*Invalid state */
          spdlog::error("Destination allocated: {} Size remain: {}", buffer->check_allocated(inst->dest_addr, buffer_id), buffer->check_remain(inst->size, buffer_id));
          spdlog::error("[Core {}] MVIN issue panic addr: {:x}, size: {} B", _id, inst->dest_addr, inst->size*_config.dram_req_size);
          buffer->print_all(buffer_id);
          exit(EXIT_FAILURE);
        }
      } else if (inst->opcode == Opcode::MOVOUT ||
                inst->opcode == Opcode::MOVOUT_POOL) {
        /* ST inst queue */
        if (buffer->check_hit(inst->dest_addr, buffer_id)) {
          inst->my_tile->live_inst++;
          inst->my_tile->inst_finished = false;
          _st_inst_queue.push(std::move(inst));
          issued = true;
        }
      }
      else {
        /* Ex inst queue */
        if (inst.get() == 0) {
          spdlog::error("null instruction!");
        }
        // if(can_issue_compute(inst)){
          if(inst->opcode == Opcode::GEMM_PRELOAD || inst->opcode == Opcode::GEMM || inst->opcode == Opcode::GEMM_OS){
            // for(int rr=0; rr<_config.num_MXU; rr++){
              uint32_t mxu = (inst->mxu_id >= 0) ? (uint32_t)inst->mxu_id % _config.num_MXU
                                                 : (ex_rr = (ex_rr + 1) % _config.num_MXU);
              if(_mxu_inst_queue[mxu].size()<mxu_buffer) {
                inst->my_tile->live_inst++;
                _mxu_inst_queue[mxu].push_back(std::move(inst));
                issued = true;
                // break;
              } 
            // }
          }else{
            // if(_vpu_inst_queue.size()<vpu_buffer){
              inst->my_tile->live_inst++;
              _vpu_inst_queue.push_back(std::move(inst));
              issued = true;
            // }
          }
        // }
      }
      if (issued) {
        _tiles[i]->instructions.pop_front();
        tile_rr = i;
        break;
      }
  }

  for (auto tile = _tiles.begin() ; tile < _tiles.end(); tile++) {
    if ((*tile)->instructions.empty() && (*tile)->inst_finished &&
        (!(*tile)->pim_tile || _waiting_pim_resps == 0)) {
      (*tile)->status = Tile::Status::FINISH;
      (*tile)->stat.cycles = _core_cycle - (*tile)->stat.start_cycle;
      (*tile)->stat.memory_stall =
          (*tile)->stat.cycles - (*tile)->stat.compute_cycles;
      _finished_tiles.push(std::move(*tile));
      _tiles.erase(tile);
      break;
    }
  }
  // if(_config.core_print_interval && _core_cycle % _config.core_print_interval == 0) {
  //   print_current_stats();
  // }
}

bool Core::running() {
  bool running = false;
  running = running || _tiles.size() > 0;
  running = running || !_vector_pipeline.empty();
  running = running || _waiting_write_reqs != 0;
  running = running || _waiting_pim_resps != 0;
  running = running || !_ld_inst_queue.empty();
  running = running || !_st_inst_queue.empty();
  running = running || !_pim_inst_queue.empty();

  for (auto& q : _compute_pipeline)   running = running || !q.empty();
  for (auto& q : _ex_inst_queue)      running = running || !q.empty();
  for (auto& q : _mxu_inst_queue)     running = running || !q.empty();
  for (auto& q : _request_pim_queue)  running = running || !q.empty();
  running = running || !_vpu_inst_queue.empty();

  return running;
}

bool Core::has_memory_request() { 
  if(!_request_queue.empty()) {
    return true;
  }
  for (auto& ch_queue : _request_pim_queue){
    if(!ch_queue.empty()) {
      std::vector<addr_type> deps = ch_queue.front().first;
      MemoryAccess* packet = ch_queue.front().second;
      if(can_issue_pim_cmd(deps, packet->buffer_id)){
        return true;
      }
    }
  }
  return false;
}

MemoryAccess* Core::top_memory_request(){
  if (!_request_queue.empty()) {
    return _request_queue.front();
  }

  for (uint32_t i = 0; i < _n_ch; i++){
    uint32_t ch = (_pim_ch_rr + i) % _n_ch;    
    if (!_request_pim_queue[ch].empty()) {
      std::vector<addr_type> deps = _request_pim_queue[ch].front().first;
      MemoryAccess* packet = _request_pim_queue[ch].front().second;
      if(can_issue_pim_cmd(deps, packet->buffer_id)){
        return packet;
      }
    }
  }
}

void Core::dump_pim_stall() {
  size_t pending = 0;
  for (auto& q : _request_pim_queue) pending += q.size();
  if (pending == 0 || has_memory_request()) return;
  spdlog::warn("[Core {}] PIM STALL clk={} pending={} waiting_resps={} tiles={}",
               _id, _core_cycle, pending, _waiting_pim_resps, _tiles.size());
  for (uint32_t ch = 0; ch < _n_ch; ch++) {
    if (_request_pim_queue[ch].empty()) continue;
    std::vector<addr_type>& deps = _request_pim_queue[ch].front().first;
    MemoryAccess* pkt = _request_pim_queue[ch].front().second;
    std::string dep_str;
    for (addr_type d : deps) {
      Sram& buf = (d >= ACCUM_SPAD_BASE) ? _acc_spad : _spad;
      dep_str += fmt::format(" {:x}(alloc={},hit={},remain={})",
          d, buf.check_allocated(d, pkt->buffer_id), buf.check_hit(d, pkt->buffer_id),
          buf.remain(d, pkt->buffer_id));
    }
    spdlog::warn("[Core {}]   ch={} opcode={} dest={:x} buf={} deps:[{}]",
                 _id, ch, (int)pkt->opcode, pkt->spad_address, pkt->buffer_id, dep_str);
  }
}

void Core::pop_memory_request() {
  assert(has_memory_request());
  if(!_request_queue.empty()){
    _request_queue.pop();
    return;
  }

  for (uint32_t i = 0; i < _n_ch; i++) {
    uint32_t ch = (_pim_ch_rr + i) % _n_ch;
    if (!_request_pim_queue[ch].empty()) { 
      std::vector<addr_type> deps = _request_pim_queue[ch].front().first;
      MemoryAccess* packet = _request_pim_queue[ch].front().second;

      Sram *buffer;
      if (packet->spad_address >= ACCUM_SPAD_BASE) {
        buffer = &_acc_spad;
      } else {
        buffer = &_spad;
      }

      if(can_issue_pim_cmd(deps, packet->buffer_id)){
        // spdlog::info("[Core {}] pim alloc addr={:x} buf={} clk={}", int(packet->opcode),
        //              packet->spad_address, packet->buffer_id, _core_cycle);
        if (buffer->check_allocated(packet->spad_address, packet->buffer_id)) {
          buffer->count_up(packet->spad_address, packet->buffer_id);
        }else{
          int ret = buffer->prefetch(packet->spad_address, packet->buffer_id, false, 1, 1);
          if (!ret) {
            buffer->print_all(packet->buffer_id);
            std::exit(EXIT_FAILURE);
          }
        }
        _request_pim_queue[ch].pop();
        _pim_ch_rr = (ch + 1) % _n_ch;
        return;
      }

    }
  }

}

void Core::push_memory_response(MemoryAccess *response) {
  assert(!response->request);  // can only push response
  if (response->opcode == Opcode::MOVOUT) {
    _waiting_write_reqs--;
  } else {
    if (response->pim_cmd) {
      assert(_waiting_pim_resps > 0);
      if(response->spad_address >= ACCUM_SPAD_BASE){
        _acc_spad.fill(response->spad_address, response->buffer_id);
      }else{
        _spad.fill(response->spad_address, response->buffer_id);
      }
      // spdlog::info("[Core {}] pim response addr={:x} buf={} clk={}", int(response->opcode),
      //                response->spad_address, response->buffer_id, _core_cycle);
      _waiting_pim_resps--;
    }
    else if (response->spad_address >= ACCUM_SPAD_BASE) {
      _acc_spad.fill(response->spad_address, response->buffer_id);
    } else {
      assert(_spad.check_allocated(response->spad_address, response->buffer_id));
      _spad.fill(response->spad_address, response->buffer_id);
    }
  }
  delete response;
}

// void Core::push_memory_response(MemoryAccess *response) {
//   assert(!response->request);  // can only push response
//   if (response->opcode == Opcode::MOVOUT) {
//     _waiting_write_reqs--;
//   } else {
//     if (response->pim_cmd) {
//       assert(_waiting_pim_resps > 0);
//       spdlog::info("[Core {}] pim response addr={:x} buf={} clk={}", int(response->opcode),
//                      response->spad_address, response->buffer_id, _core_cycle);
//       _waiting_pim_resps--;
//     }
//     if (response->spad_address >= ACCUM_SPAD_BASE) {
//       _acc_spad.fill(response->spad_address, response->buffer_id);
//     } else if(response->pim_cmd){
//       _spad.fill(response->spad_address, response->buffer_id);
//     }
//     else {
//       assert(_spad.check_allocated(response->spad_address, response->buffer_id));
//       _spad.fill(response->spad_address, response->buffer_id);
//     }
//   }
//   delete response;
// }

bool Core::can_issue_compute(std::unique_ptr<Instruction>& inst) {
  bool result = true;
  int spad_id_rr = (inst->spad_id + 1) % 2;
  Act_source act_source = inst->act_source;
  addr_type act_addr = inst->src_addrs[0];
  bool arrive_act_rr = _spad.check_hit(act_addr,spad_id_rr);

  if(act_source==Act_source::SPAD && arrive_act_rr){
    _spad.copyAct(act_addr, inst->spad_id);
  }

  for (addr_type addr : inst->src_addrs) {
    if (inst->src_from_accum && addr >= ACCUM_SPAD_BASE) {
      result = result && _acc_spad.check_hit(addr, inst->accum_spad_id);
    } else {
      result = result && _spad.check_hit(addr, inst->spad_id);
    }
  }
  if (!result) {
    for (addr_type addr : inst->src_addrs) {
      spdlog::trace("Core[{}] Dependency fail : {} , {}", _id, addr,
                    _spad.check_hit(addr, inst->spad_id));
    }
  }
  return result;
}

// bool Core::can_issue_pim_cmd(std::unique_ptr<Instruction>& inst){
//   bool result = true;
//   for(auto mac_res : inst->){
//     if (mac_res >= ACCUM_SPAD_BASE){
//       result = result && _acc_spad.check_hit(mac_res, inst->accum_spad_id);
//     }else{
//       result = result && _spad.check_hit(mac_res, inst->accum_spad_id);
//     }
//   }
//   return result;
// }

bool Core::can_issue_pim_cmd(std::vector<addr_type> dep_addrs, int spad_id ){
  bool result = true;
  for(uint32_t addr : dep_addrs){
    if (addr >= ACCUM_SPAD_BASE){
      result = result && _acc_spad.check_hit(addr, spad_id);
    }else{
      result = result && _spad.check_hit(addr, spad_id);
    }
  }
  
  return result;
}

void Core::print_stats() {
  update_stats();
  spdlog::info(
      "Core [{}] : MatMul active cycle {} Vector active cycle {} ",
      _id, _stat_tot_matmul_cycle, _stat_tot_vec_compute_cycle);

  spdlog::info(
      "Core [{}] : Memory unit idle cycle {} Systolic bubble cycle {} "
      "Core idle cycle {} ",
      _id, _stat_tot_memory_idle_cycle, _stat_tot_systolic_bubble_cycle, _stat_tot_idle_cycle);

  spdlog::info("Core [{}] : Systolic Array Utilization(%) {:.2f} ({:.2f}% PE util), Vector Unit Utilization(%) {:.2f}, Total cycle: {}",
      _id, static_cast<float>(_stat_tot_systolic_active_cycle * 100) / _core_cycle,
      static_cast<float>(_stat_tot_matmul_cycle * 100) / _core_cycle,
      static_cast<float>(_stat_tot_vec_compute_cycle * 100) / _core_cycle, _core_cycle);
}

void Core::print_current_stats() {
  auto level = spdlog::level::info;
  if(_id != 0) 
    level = spdlog::level::debug;
    spdlog::log(level,
      "Core [{}] : MatMul active cycle {} Vector active cycle {} ",
      _id, _stat_matmul_cycle, _stat_vec_compute_cycle);

  spdlog::log(level,
      "Core [{}] : issued tile {} ", _id, _tiles.size());

  spdlog::log(level,
      "Core [{}] : Memory unit idle cycle {} Systolic bubble cycle {} "
      "Core idle cycle {} ",
      _id, _stat_memory_idle_cycle, _stat_systolic_bubble_cycle, _stat_idle_cycle);
  spdlog::log(level,"Core [{}] : Systolic Array Utilization(%) {:.2f} ({:.2f}% PE util), Vector Unit Utilization(%) {:.2f}, Total cycle: {}",
      _id, static_cast<float>(_stat_systolic_active_cycle * 100) / _config.core_print_interval,
      static_cast<float>(_stat_matmul_cycle * 100) / _config.core_print_interval,
      static_cast<float>(_stat_vec_compute_cycle * 100) / _config.core_print_interval, _core_cycle);
  update_stats();
}

void Core::update_stats() {
  _stat_tot_compute_cycle += _stat_compute_cycle;
  _stat_tot_systolic_active_cycle += _stat_systolic_active_cycle;
  _stat_tot_systolic_bubble_cycle += _stat_systolic_bubble_cycle;
  _stat_tot_memory_idle_cycle += _stat_memory_idle_cycle;
  _stat_tot_idle_cycle += _stat_idle_cycle;
  _stat_tot_vec_compute_cycle += _stat_vec_compute_cycle;
  _stat_tot_matmul_cycle += _stat_matmul_cycle;
  _stat_compute_cycle = 0;
  _stat_systolic_active_cycle = 0;
  _stat_systolic_bubble_cycle = 0;
  _stat_memory_idle_cycle = 0;
  _stat_idle_cycle = 0;
  _stat_vec_compute_cycle = 0;
  _stat_matmul_cycle = 0;
}

void Core::finish_compute_pipeline(){
  for(int i=0; i<_config.num_MXU; i++){
    if (!_compute_pipeline[i].empty() &&
        _compute_pipeline[i].front()->finish_cycle <= _core_cycle) {
      std::unique_ptr<Instruction> inst = std::move(_compute_pipeline[i].front());
      if (inst->dest_addr >= ACCUM_SPAD_BASE)
        _acc_spad.fill(inst->dest_addr, inst->accum_spad_id);
      else
        _spad.fill(inst->dest_addr, inst->spad_id);
      inst->my_tile->live_inst--;
      if(inst->my_tile->live_inst == 0) {
        spdlog::trace("Finished last GEMM {}", inst->spad_id);
        inst->my_tile->inst_finished = true;
      }
      double compute_size = inst->tile_k * inst->tile_m * inst->tile_n
                              / (_config.core_config[_id].core_height * _config.core_config[_id].core_width);
      spdlog::trace("Compute size {} tile m {} tile k {} tile n {}", inst->compute_size, inst->tile_m, inst->tile_k, inst->tile_n);
      spdlog::trace("Compute size {} , compute time {}", compute_size, inst->finish_cycle - inst->start_cycle);
      _stat_matmul_cycle += compute_size;
      _compute_pipeline[i].pop_front();
    }
  }
}

void Core::finish_vector_pipeline() {
  if (!_vector_pipeline.empty() &&
      _vector_pipeline.front()->finish_cycle <= _core_cycle) {
    std::unique_ptr<Instruction> inst = std::move(_vector_pipeline.front());
    if (inst->dest_addr >= ACCUM_SPAD_BASE) {
      if(!_acc_spad.check_allocated(inst->dest_addr, inst->accum_spad_id)) {
        spdlog::error("Vector pipeline -> accum");
        spdlog::error("Destination not allocated {}", inst->dest_addr);
      }
      _acc_spad.fill(inst->dest_addr, inst->accum_spad_id);
    }
    else {
      if(!_spad.check_allocated(inst->dest_addr, inst->accum_spad_id)) {
        spdlog::error("Vector pipeline -> spad");
        spdlog::error("Destination not allocated {}", inst->dest_addr);
      }
      _spad.fill(inst->dest_addr, inst->spad_id);
    }
      
    inst->my_tile->live_inst--;
    if(inst->my_tile->live_inst == 0)
      inst->my_tile->inst_finished = true;
    _vector_pipeline.pop();
  }
}

void Core::handle_ld_inst_queue() {
  if (!_ld_inst_queue.empty()) {
    std::unique_ptr<Instruction> front = std::move(_ld_inst_queue.front());
    if (front->opcode == Opcode::MOVIN) {
      bool prefetched = false;
      Sram *buffer;
      int buffer_id;
      if (front->dest_addr >= ACCUM_SPAD_BASE) {
        buffer = &_acc_spad;
        buffer_id = front->accum_spad_id;
      } else {
        buffer = &_spad;
        buffer_id = front->spad_id;
      }
      if (front->size==0) {
        spdlog::error("Destination size is 0! opcode: {}, addr: 0x{:x}", (int)front->opcode, front->dest_addr);
      }
      int ret = buffer->prefetch(front->dest_addr, buffer_id, front->isActivation, front->size, front->size);
      if (!ret) {
        spdlog::error("Destination allocated: {} Size remain: {}", buffer->check_allocated(front->dest_addr, buffer_id), buffer->check_remain(front->size, buffer_id));
        spdlog::error("instruction panic opcode: {:x}, addr: {:x}, size: {} B", (int)front->opcode, front->dest_addr, front->size*_config.dram_req_size);
        std::exit(EXIT_FAILURE);
      }
      if(!front->isActivation || front->act_source == Act_source::HBM){
        for (addr_type addr : front->src_addrs) {
          assert(front->base_addr != GARBEGE_ADDR);
          MemoryAccess *access =
              new MemoryAccess({.id = generate_mem_access_id(),
                                .dram_address = addr + front->base_addr,
                                .spad_address = front->dest_addr,
                                .size = _config.dram_req_size,
                                .opcode = front->opcode,
                                .request = true,
                                .isActivation = front->isActivation,
                                .act_source = front->act_source,
                                .core_id = _id,
                                .start_cycle = _core_cycle,
                                .buffer_id = buffer_id});
          _request_queue.push(access);
        }
      }
      front->my_tile->live_inst--;
      _ld_inst_queue.pop();
    } else {
      assert(0);
    }
  }
}

void Core::handle_pim_inst_queue() {
  if (!_pim_inst_queue.empty()) {
    // std::unique_ptr<Instruction> front = std::move(_pim_inst_queue.front());
    std::unique_ptr<Instruction>& front = _pim_inst_queue.front();
    if(front->pim_cmd){

      bool prefetched = false;
      Sram *buffer;
      int buffer_id;
      if (front->dest_addr >= ACCUM_SPAD_BASE) {
        buffer = &_acc_spad;
        buffer_id = front->accum_spad_id;
      } else {
        buffer = &_spad;
        buffer_id = front->spad_id;
      }
      std::vector<PimAddr> addrs = front->pim_addrs;

      for (int ch=0; ch<addrs.size(); ch++) {
        for(int i=0; i<addrs[ch].src_addrs.size(); i++){
          Opcode opcode = addrs[ch].opcodes[i];
          addr_type src = addrs[ch].src_addrs[i];
          addr_type dest = addrs[ch].dest_addrs[i];
          std::vector<addr_type> dep = addrs[ch].dep_addrs[i];

            assert(front->base_addr != GARBEGE_ADDR);

            MemoryAccess *access =
                  new MemoryAccess({.id = generate_mem_access_id(),
                                .dram_address = src + front->base_addr,
                                .spad_address = dest,
                                .size = _config.dram_req_size,
                                .opcode = opcode,
                                .pim_cmd = true,
                                .request = true,
                                .isActivation = front->isActivation,
                                .act_source = front->act_source,
                                .core_id = _id,
                                .start_cycle = _core_cycle,
                                .buffer_id = buffer_id});
            _request_pim_queue[ch].push( {dep, access});
            _waiting_pim_resps++;
          }
        }
        front->my_tile->live_inst--;
        if(front->my_tile->live_inst == 0) {
          spdlog::trace("Finished last pim cmd {}", front->spad_id);
          front->my_tile->inst_finished = true;
        }
        _pim_inst_queue.pop();
      
    } else {
      assert(0);
    }
  }
}



void Core::handle_st_inst_queue() {
  if (!_st_inst_queue.empty()) {
    std::unique_ptr<Instruction>& front = _st_inst_queue.front();
    if (front->opcode == Opcode::MOVOUT || front->opcode == Opcode::MOVOUT_POOL) {
      Sram *buffer;
      int buffer_id;
      if (front->dest_addr >= ACCUM_SPAD_BASE) {
        buffer = &_acc_spad;
        buffer_id = front->accum_spad_id;
      } else {
        buffer = &_spad;
        buffer_id = front->spad_id;
      }
      if(buffer->check_hit(front->dest_addr, buffer_id)) {
        for (addr_type addr : front->src_addrs) {
          assert(front->base_addr != GARBEGE_ADDR);
          MemoryAccess *access =
              new MemoryAccess{.id = generate_mem_access_id(),
                              .dram_address = addr + front->base_addr,
                              .spad_address = front->dest_addr,
                              .size = _config.dram_req_size,
                              .opcode = front->opcode,
                              .request = true,
                              .isActivation = false,
                              .core_id = _id,
                              .start_cycle = _core_cycle,
                              .buffer_id = buffer_id};
          _waiting_write_reqs++;
          _request_queue.push(access);
        }
        front->my_tile->live_inst--;
        if(front->my_tile->live_inst == 0) {
          spdlog::trace("Finished last store {}", front->spad_id);
          front->my_tile->inst_finished = true;
        }
        _st_inst_queue.pop();
      }
    } else {
      assert(0);
    }
  }
}

cycle_type Core::calculate_add_tree_iterations(uint32_t vector_size) {
  uint32_t calculation_unit = _config.core_config[_id].vector_process_bit >> 3;
  if (vector_size <= calculation_unit) {
    return 1;
  }
  uint32_t ret = vector_size / calculation_unit;
  if (vector_size % calculation_unit != 0) {
    ret++;
  }
  return ret + calculate_add_tree_iterations(ret);
}

cycle_type Core::calculate_vector_op_iterations(uint32_t vector_size) {
  uint32_t calculation_unit = _config.core_config[_id].vector_process_bit >> 3;
  uint32_t ret = vector_size / calculation_unit;
  if (vector_size % calculation_unit != 0) {
    ret++;
  }
  return ret;
}