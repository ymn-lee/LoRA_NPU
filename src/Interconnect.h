#ifndef INTERCONNECT_H
#define INTERCONNECT_H
#include "Common.h"
// #include "booksim2/Interconnect.hpp"
#include "helper/HelperFunctions.h"

class Interconnect {
 public:
  virtual ~Interconnect() = default;
  virtual bool running() = 0;
  virtual void cycle() = 0;
  virtual void push(uint32_t src, uint32_t dest, MemoryAccess* request) = 0;
  virtual bool is_full(uint32_t src, MemoryAccess* request) = 0;
  virtual bool is_empty(uint32_t nid) = 0;
  virtual MemoryAccess* top(uint32_t nid) = 0;
  virtual void pop(uint32_t nid) = 0;
  virtual void print_stats() = 0;
  uint32_t c_clk=0;

 protected:
  SimulationConfig _config;
  uint32_t _n_nodes;
  uint64_t _cycles;
};

class SimpleInterconnect : public Interconnect {
 public:
  SimpleInterconnect(SimulationConfig config);
  virtual bool running() override;
  virtual void cycle() override;
  virtual void push(uint32_t src, uint32_t dest,
                    MemoryAccess* request) override;
  virtual bool is_full(uint32_t src, MemoryAccess* request) override;
  virtual bool is_empty(uint32_t nid) override;
  virtual MemoryAccess* top(uint32_t nid) override;
  virtual void pop(uint32_t nid) override;
  virtual void print_stats() override {}

 private:
  void route_packet(int src_node, int src_lane);

  uint32_t _latency;
  uint32_t _lanes_per_node;

  struct Packet {
    cycle_type ready_cycle;
    uint32_t dest_node;
    MemoryAccess* access;
  };

  std::vector<std::vector<std::queue<Packet>>> _input_buffers;
  std::vector<std::vector<std::queue<MemoryAccess*>>> _output_buffers;

  std::vector<int> _rr_push_lane;       
  std::vector<int> _rr_cycle_src_lane; 
  std::vector<int> _rr_cycle_dst_lane;  
  std::vector<int> _rr_pop_lane;    
  int _rr_node = 0;   
};

#endif
