#include "Interconnect.h"
#include "Common.h"
// #include "booksim2/Interconnect.hpp"
#include <atomic>
#include <cmath>
#include <filesystem>

namespace fs = std::filesystem;

SimpleInterconnect::SimpleInterconnect(SimulationConfig config)
  :  _latency(config.icnt_latency) {
  spdlog::info("Initialize SimpleInterconnect");
  _cycles = 0;
  _config = config;
  _lanes_per_node = config.num_MXU * 2;
  _n_nodes = config.num_cores * _config.icnt_injection_ports_per_core + config.dram_channels;

  _input_buffers.resize(_n_nodes);
  _output_buffers.resize(_n_nodes);
  _rr_push_lane.resize(_n_nodes, 0);
  _rr_cycle_src_lane.resize(_n_nodes, 0);
  _rr_cycle_dst_lane.resize(_n_nodes, 0);
  _rr_pop_lane.resize(_n_nodes, 0);

  for (int node = 0; node < _n_nodes; node++) {
    _input_buffers.at(node).resize(_lanes_per_node);
    _output_buffers.at(node).resize(_lanes_per_node);
  }
}


bool SimpleInterconnect::running() {
  return false;
}

void SimpleInterconnect::cycle() {
  //  Route packets from input buffers to output buffers
  for (int lane_i = 0; lane_i < _lanes_per_node; lane_i++) {
    for (int node_i = 0; node_i < _n_nodes; node_i++) {
      int node = (node_i + _rr_node) % _n_nodes;
      int src_lane = (lane_i + _rr_cycle_src_lane[node]) % _lanes_per_node;
      if (!_input_buffers[node][src_lane].empty()) {
        route_packet(node, src_lane);
      }
    }
  }

  for (int node = 0; node < _n_nodes; node++) {
    _rr_cycle_src_lane[node] = (_rr_cycle_src_lane[node] + 1) % _lanes_per_node;
  }
  _rr_node = (_rr_node + 1) % _n_nodes;
  _cycles++;
}

// Simple Crossbar Network
void SimpleInterconnect::route_packet(int src_node, int src_lane) {
  Packet& packet = _input_buffers[src_node][src_lane].front();
  uint32_t dest = packet.dest_node;

  for (int lane_o = 0; lane_o < _lanes_per_node; lane_o++) {
    int dst_lane = (lane_o + _rr_cycle_dst_lane[dest]) % _lanes_per_node;
    if (_output_buffers[dest][dst_lane].empty() && packet.ready_cycle <= _cycles) {
      _output_buffers[dest][dst_lane].push(packet.access);
      _input_buffers[src_node][src_lane].pop();
      return;
    }
    _rr_cycle_dst_lane[dest] = (dst_lane + 1) % _lanes_per_node;
  }
}

void SimpleInterconnect::push(uint32_t src, uint32_t dest, MemoryAccess* request) {
  for (int lane = 0; lane < _lanes_per_node; lane++) {
    int rr_lane = (lane + _rr_push_lane[src]) % _lanes_per_node;
    if (_input_buffers[src][rr_lane].empty()) {
      Packet packet;
      packet.ready_cycle = _cycles + _latency;
      packet.dest_node = dest;
      packet.access = request;
      _input_buffers[src][rr_lane].push(packet);
      _rr_push_lane[src] = (rr_lane + 1) % _lanes_per_node;
      return;
    }
  }
}

bool SimpleInterconnect::is_full(uint32_t nid, MemoryAccess* request) {
  for (int lane = 0; lane < _lanes_per_node; lane++) {
    if (_input_buffers[nid][lane].empty()) {
      return false;
    }
  }
  return true;
}

bool SimpleInterconnect::is_empty(uint32_t nid) {
  for (int lane = 0; lane < _lanes_per_node; lane++) {
    if (!_output_buffers[nid][lane].empty()) {
      return false;
    }
  }
  return true;
}

MemoryAccess* SimpleInterconnect::top(uint32_t nid) {
  assert(!is_empty(nid));

  int last_lane = _rr_pop_lane[nid];
  for (int lane = 0; lane < _lanes_per_node; lane++) {
    int rr_lane = (lane + last_lane) % _lanes_per_node;
    if (!_output_buffers[nid][rr_lane].empty()) {
      return _output_buffers[nid][rr_lane].front();
    }
  }
  return nullptr;
}

void SimpleInterconnect::pop(uint32_t nid) {
  int last_lane = _rr_pop_lane[nid];
  int rr_lane = last_lane;
  for (int lane = 0; lane < _lanes_per_node; lane++) {
    rr_lane = (lane + last_lane) % _lanes_per_node;
    if (!_output_buffers[nid][rr_lane].empty()) {
      _output_buffers[nid][rr_lane].pop();
      break;
    }
  }
  _rr_pop_lane[nid] = (rr_lane + 1) % _lanes_per_node;
}

