#include "LanguageScheduler.h"
#include "IterLevelScheduler.h"
#include <fstream>
#include <algorithm>
#include <random>
#include <cmath>

std::unique_ptr<LangScheduler> LangScheduler::create(std::string name, std::string path, 
                                                      std::unique_ptr<LanguageModel> model,
                                                      SimulationConfig config,
                                                      json info) {
  if(info["scheduler"] == "simple") {
    spdlog::info("Simple Language scheduler selected");
    return std::make_unique<LangScheduler>(name, path, std::move(model), config, info["scheduler_config"]);
  }
  else if(info["scheduler"] == "iter") {
    spdlog::info("Iter Language scheduler selected");
    return std::make_unique<IterLevelScheduler>(name, path, std::move(model), config, info["scheduler_config"]);
  }
  else {
    spdlog::error("Invalid scheduler type: {}", info["scheduler"]);
    throw std::runtime_error("Invalid scheduler type");
    return nullptr;
  }

  
}

LangScheduler::LangScheduler(std::string name, std::string path, std::unique_ptr<LanguageModel> model, 
                             SimulationConfig config, json _scheduler_config) {
  _name = name;
  _config = config;
  _scheduler_config = _scheduler_config;
  _language_model = std::move(model);
  json model_config = _language_model->get_model_config();
  _run_single_layer = _language_model->is_run_single_layer();
  _num_layers = model_config["num_hidden_layers"];
  _num_layers = _num_layers / (uint64_t) model_config["pipeline_parallel_size"];
  _num_sim_layers = _run_single_layer ? 1 : _num_layers;
  _num_attention_heads = model_config["num_attention_heads"];
  _num_kv_heads = model_config["num_kv_heads"];
  _hidden_size = model_config["hidden_size"];
  _cache_dim = _hidden_size / _num_attention_heads * _num_kv_heads;
  _max_seq_length = model_config["max_seq_length"];
  if(_scheduler_config.contains("max_batch_size"))
    _max_batch_size = _scheduler_config["max_batch_size"];
  else 
    _max_batch_size = 0;
  if(_scheduler_config.contains("check_mem_size"))
    _check_mem_size = _scheduler_config["check_mem_size"];
  else
    _check_mem_size = true;
  _cycle = 0;
  _max_dims = {_max_seq_length, _cache_dim};
  reserve_kv();
  parse_request_trace(path);
  assign_lora_mapping(_request_queue.size());
  spdlog::info("num layer {} num sim layer {}", _num_layers, _num_sim_layers);
}

bool LangScheduler::can_schedule_model() {
  return !_model_queue.empty();
}

std::unique_ptr<Model> LangScheduler::pop_model() {
  std::unique_ptr<Model> model = std::move(_model_queue.front());
  _model_queue.pop();
  return model;
}

void LangScheduler::cycle() {
  _cycle++;
  //Reqeust Queue to Active Requests if active is empty
  if(_active_requests.empty()) {
    uint32_t batch_idx = 0;
    while(!_request_queue.empty()) {
      if(_request_queue.front()->request_time <= _cycle) {
        init_request(_request_queue.front(), batch_idx);
        _active_requests[_request_queue.front()->request_id] = std::move(_request_queue.front());
        _request_queue.pop();
        batch_idx++;
      }
      else {
        break;
      }
      if(_max_batch_size > 0 && _active_requests.size() >= _max_batch_size) {
        break;
      }
    }
  }

  //Active Requests to Model Queue
  if(_model_queue.empty() && _requests_in_model.empty()) {
    init_inputs_and_model();
  }
}

void LangScheduler::finish_model(uint32_t model_id) {
  for(auto req_id : _requests_in_model[model_id]) {
    std::vector<uint32_t> new_cache_dim;
    if(!_active_requests[req_id]->gen_phase) {
      uint32_t promtp_len = _active_requests[req_id]->prompt_length;
      _active_requests[req_id]->gen_phase = true;
      _active_requests[req_id]->current_length += promtp_len + 1;
    }
    else {
      _active_requests[req_id]->current_length += 1;
    }
    new_cache_dim = {_active_requests[req_id]->current_length, _cache_dim};
    for(uint32_t i = 0; i < _num_sim_layers; i++) {
        _active_requests[req_id]->key_cache[i]->resize_tensor(new_cache_dim);
        _active_requests[req_id]->value_cache[i]->resize_tensor(new_cache_dim);
    }
    _active_requests[req_id]->running = false;
    if(_active_requests[req_id]->current_length > _active_requests[req_id]->target_length) {
      _active_requests[req_id]->finish_time = _cycle;
      spdlog::info("Request {} completed in {} cycles", req_id, _active_requests[req_id]->finish_time - _active_requests[req_id]->start_time);
      _active_requests.erase(req_id);
    }
  }
  _requests_in_model.erase(model_id);
}

bool LangScheduler::busy() {
  return !_model_queue.empty() || !_active_requests.empty() || !_request_queue.empty();
}

uint64_t LangScheduler::get_kv_memory_size() {
  uint64_t kv_size = 0;
  for(auto iter = _active_requests.begin(); iter != _active_requests.end(); iter++) {
    for(uint32_t i = 0; i < _num_sim_layers; i++) {
      kv_size += iter->second->key_cache[i]->get_size() + iter->second->value_cache[i]->get_size();
    }
  }
  if(_run_single_layer)
    kv_size *= _num_layers;
  return kv_size;
}

void LangScheduler::parse_request_trace(std::string path) {
  std::ifstream trace_file(path);
  if (!trace_file.is_open()) {
    spdlog::error("Failed to open trace file: {}", path);
    return;
  }
  //Parse CSV input (prompt_length, target_length) and create LangRequest objects
  std::string line;
  uint32_t id = 0;
  std::getline(trace_file, line); //Skip header
  uint64_t time_offset = 0;
  while (std::getline(trace_file, line)) {
    std::stringstream ss(line);
    std::string time, seq_length;
    std::getline(ss, time, ',');
    std::getline(ss, seq_length, ',');

    std::unique_ptr<LangRequest> request = std::make_unique<LangRequest>();
    time_offset += std::stoull(time);
    request->request_id = id++;
    request->request_time = time_offset;
    request->start_time = 0;
    request->running = false;
    request->prompt_length = std::stoi(seq_length);
    request->target_length = std::stoi(seq_length) + 1;
    if(_config.run_prefill){
      request->current_length = 0;
    }else{
      request->current_length = std::stoi(seq_length);
    }
    
    _request_queue.push(std::move(request));
  }
  trace_file.close();
}


void LangScheduler::assign_lora_mapping(uint32_t num_requests) {
  uint32_t num_lora = _config.num_lora;
  if (num_lora == 0 || _config.lora_dist == LoRA_Dist::NONE) {
    for (uint32_t req = 0; req < num_requests; req++)
      _mapping_lora[req] = -1;
    return;
  }

  std::vector<int32_t> assignment_lora(num_requests, 0);
  if (_config.lora_dist == LoRA_Dist::UNIFORM) {
    for (uint32_t req = 0; req < num_requests; req++)
      assignment_lora[req] = (uint64_t)req * num_lora / num_requests;
  }
  else if (_config.lora_dist == LoRA_Dist::POWER) {
    double alpha = 1.0;

    double normalization = 0.0;
    for (uint32_t k = 0; k < num_lora; k++)
      normalization += 1.0 / std::pow(k + 1, alpha);

    std::vector<uint32_t> quota(num_lora, 0);
    uint32_t remain = num_requests;
    for (uint32_t k = 0; k < num_lora && remain > 0; k++) {
      uint32_t q = (uint32_t)(num_requests / (std::pow(k + 1, alpha) * normalization) + 0.5);
      quota[k] = std::min(q, remain);
      remain -= quota[k];
    }
    quota[0] += remain;

    uint32_t req = 0;
    for (uint32_t k = 0; k < num_lora; k++)
      for (uint32_t i = 0; i < quota[k]; i++)
        assignment_lora[req++] = k;
    assert(req == num_requests);
  }

  _requests_per_lora.assign(num_lora, 0);
  for (uint32_t req = 0; req < num_requests; req++) {
    _mapping_lora[req] = assignment_lora[req];
    _requests_per_lora[assignment_lora[req]]++;
  }
  // spdlog::info("[LoRA] {} requests over {} adapters (rank {}), requests per adapter: {}",
  //              num_requests, num_lora, _config.lora_rank, _requests_per_lora);
}

void LangScheduler::reserve_kv(){

  for(int b=0; b<_max_batch_size; b++){
    std::unique_ptr<LangRequest> req = std::make_unique<LangRequest>();;
    req->key_cache.resize(_num_sim_layers);
    req->value_cache.resize(_num_sim_layers);

    for(uint32_t i = 0; i < _num_sim_layers; i++) {
      req->key_cache[i] = 
        std::make_unique<Tensor>(_language_model->get_root_node_id(), name_gen(LAYER(i), "KeyCache"),  _max_dims, _config.precision, true);
      req->value_cache[i] = 
        std::make_unique<Tensor>(_language_model->get_root_node_id(), name_gen(LAYER(i), "ValueCache"), _max_dims, _config.precision, true);
      _reserved_kv[b] = std::move(req);
    }
  }

  finalize_kv_alloc(_config, get_base_addr());

}

void LangScheduler::init_request(std::unique_ptr<LangRequest>& request, uint32_t batch_idx) {
  request->start_time = _cycle;
  request->gen_phase = false;
  request->running = false;
  
  request->key_cache.resize(_num_sim_layers);
  request->value_cache.resize(_num_sim_layers);
  std::vector<uint32_t> first_dims = { request->current_length, _cache_dim};
  for(uint32_t i = 0; i < _num_sim_layers; i++) {
    addr_type key_addr = _reserved_kv[batch_idx]->key_cache[i]->get_address();
    addr_type value_addr = _reserved_kv[batch_idx]->value_cache[i]->get_address();
    request->key_cache[i] = std::make_unique<Tensor>(_language_model->get_root_node_id(), name_gen(LAYER(i), "KeyCache"), _config.precision);
    request->value_cache[i] = std::make_unique<Tensor>(_language_model->get_root_node_id(), name_gen(LAYER(i), "ValueCache"), _config.precision);
    request->key_cache[i]->define_tensor(key_addr,first_dims);
    request->value_cache[i]->define_tensor(value_addr,first_dims);
  }
}

void LangScheduler::init_inputs_and_model() {
  //Init inputs
  std::vector<LangInput> inputs;
  uint32_t num_tokens = 0;
  for(auto it = _active_requests.begin(); it != _active_requests.end(); it++) {
    if(it->second->running == false) {
      LangInput input;
      input.lora_id = _mapping_lora.at(it->first);
      input.request_id = it->first;
      if(it->second->gen_phase || !_config.run_prefill) {
        if(_config.run_prefill){
          input.seq_length = 1;
          input.context_length = it->second->current_length;
        }else{
          input.seq_length = 1;
          input.context_length = it->second->prompt_length;
        }
      }
      else {
        input.seq_length = it->second->prompt_length;
        input.context_length = it->second->current_length;
      }
      for(uint32_t i = 0; i < _num_sim_layers; i++) {
        input.key_cache.push_back(it->second->key_cache[i].get());
        input.value_cache.push_back(it->second->value_cache[i].get());
      }
      num_tokens += input.seq_length;
      inputs.push_back(input);
    }
    if(_max_batch_size > 0 && inputs.size() >= _max_batch_size) {
      break;
    }
  }
  //Init model
  if(!inputs.empty()){
    auto infer_model = _language_model->generate_model(inputs);
    for(auto input : inputs) {
      _active_requests[input.request_id]->running = true;
      _requests_in_model[infer_model->get_id()].push_back(input.request_id);
    }
    _model_queue.push(std::move(infer_model));
    float weight_size = _language_model->get_weight_size() /(1.0 GB);
    float kv_size = get_kv_memory_size() /(1.0 GB);
    float act_size = _language_model->get_act_size() /(1.0 GB) * num_tokens;
    float tot_mem = weight_size + kv_size + act_size;
    spdlog::info("Total Memory Usage: {:.2f} GB", tot_mem);
    spdlog::info("Weight Memory Usage: {:.2f} GB", weight_size);
    spdlog::info("KV Memory Usage: {:.2f} GB", kv_size);
    spdlog::info("Activation Memory Usage: {:.2f} GB", act_size);
    
    if(_config.dram_size < tot_mem && _config.dram_size > 0) {
      if(_check_mem_size) {
        spdlog::error("Memory Usage exceeds the memory size limit {} GB/{} GB", tot_mem, _config.dram_size);
        exit(EXIT_FAILURE);
      }
      else {
        spdlog::warn("Memory Usage exceeds the memory size limit {} GB/{} GB", tot_mem, _config.dram_size);
      }
    }
  }
}
