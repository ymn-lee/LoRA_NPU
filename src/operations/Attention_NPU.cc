#include "Attention_NPU.h"
#include "../Model.h"
#include "../Tensor.h"
#include "GemmWS.h"
#include "Softmax.h"
#include <random>

Attention_NPU::Attention_NPU(SimulationConfig config, Model* model, 
        std::string name, std::map<std::string, std::string>& attributes, uint32_t target_core)
    :Operation(config, model, name, attributes, target_core) {
    _batch_size = std::stoi(get_attribute("batch_size"));
    // _q_len = std::stoi(get_attribute("num_tokens"));
    _nh = std::stoi(get_attribute("num_heads"));
    _nkvh = std::stoi(get_attribute("num_kv_heads"));
    _dmodel = std::stoi(get_attribute("hidden_size"));
    _dk = _dmodel / _nh;
    _blocks_per_head.resize(_batch_size, 0);
}

void Attention_NPU::initialize_tiles(MappingTable& mapping_table) {
    // _seq.resize(_batch_size);
    _input_shape = get_input(0)->get_dims();
    _q_len = _input_shape[0];
    _seq = get_input(1)->get_dims()[0];
    _query_shape.resize(_batch_size);
    _key_shape.resize(_batch_size);
    _value_shape.resize(_batch_size);
    is_prefill = _q_len != 1 ? true : false;

    for(int b=0; b<_batch_size; b++){
    //     _input_shape = get_input(b*3+0)->get_dims();
    //     _weight_shape = get_input(b*3+1)->get_dims();
    //     _q_len[b] = _input_shape[0];
    //     _seq[b] = get_input(b*3+1)->get_dims()[0]; //key first dim

    //     _query_shape[b] = std::vector<uintc32_t>{_nh, _seq, _dk};
    //     _key_shape[b] = std::vector<uint32_t>{_nkvh, _seq, _dk};
    //     _value_shape[b] = std::vector<uint32_t>{_nkvh, _seq, _dk};

    _output_shape =  {_q_len, _dmodel};
    auto output_tensor = std::make_unique<Tensor> (
            _id, name_gen(_name, "output"), _output_shape, _config.precision, false);
        _outputs.push_back(output_tensor.get()->get_id());
        _model->add_tensor(std::move(output_tensor));
    }

    Mapping mapping;
    temp_calculate_loops(mapping);

    int core_id = -1;
    uint32_t fused_op_id = 0;
    for(uint32_t N = 0; N < mapping.tile_out_loop.N; N++){
        bool accm = false;
        for(int M = 0; M < mapping.tile_out_loop.M; M++) {
            if (M == 0) {
                core_id = (core_id + 1) % _config.num_cores;
            }
            std::unique_ptr<Tile> tile = std::make_unique<Tile>(Tile{
                .status = Tile::Status::INITIALIZED,
                .optype = get_name(),
                .layer_id = _id,
                .fused_op_id = fused_op_id++,
                .batch = N,
                .Q = 1,
                .P = 1, 
                .M = M,
                .C = 1,
                .S = 1,
                .R = 1,
                .accum = M != 0,
                .core_id = core_id,
            });
            _tiles.push_back(std::move(tile));
            initialize_instructions(_tiles.back().get(), mapping, N);
        }
    }

    // for (int b=0; b<_batch_size; b++){
    //     // _input_shape = get_input(b*3+0)->get_dims();
    //     // _weight_shape = get_input(b*3+1)->get_dims();
    //     // _q_len = _input_shape[0];
    //     // _seq = get_input(b*3+1)->get_dims()[0]; //key first dim

    //     // _output_shape =  {_seq, _dmodel};
    //     // auto output_tensor = std::make_unique<Tensor> (
    //     //     _id, name_gen(_name, "output"), _output_shape, _config.precision, false);
    //     // _outputs.push_back(output_tensor.get()->get_id());
    //     // _model->add_tensor(std::move(output_tensor));
    //     // _liner_output_shape = std::vector<uint32_t>{_seq, _weight_shape[1]};
    //     // // _query_shape = std::vector<uint32_t>{_nh, _seq, _dk};
    //     // // _key_shape = std::vector<uint32_t>{_nkvh, _seq, _dk};
    //     // // _value_shape = std::vector<uint32_t>{_nkvh, _seq, _dk};
    //     // Mapping mapping;
        
    //     // /* Create linear node and tensors */
    //     // uint32_t fused_op_id = 0;
    //     // /* Fused Attention body */
    //     // int core_id = -1;
    //     // calculate_loops(mapping, b);
    //     // spdlog::info("Mapping info {}", mapping.to_string());
        
    //     for (uint32_t N = 0; N < mapping.tile_out_loop.N; N++) {
    //         int kv_idx = N / _blocks_per_head[b];
    //         // int kv_idx = N;
    //         int q_heads_per_kv = _nh / _nkvh;
    //         int qlen_offset = mapping.tile_out_loop.N / _nkvh;
    //         //int head_off = N / qlen_offset * q_heads_per_kv;
    //         for(int M = 0; M < mapping.tile_out_loop.M; M++) {
    //             if (M == 0) {
    //                 core_id = (core_id + 1) % _config.num_cores;
    //             }
    //             std::unique_ptr<Tile> tile = std::make_unique<Tile>(Tile{
    //                 .status = Tile::Status::INITIALIZED,
    //                 .optype = get_name(),
    //                 .layer_id = _id,
    //                 .fused_op_id = fused_op_id++,
    //                 .batch = N,
    //                 .Q = 1,
    //                 .P = 1, 
    //                 .M = (uint32_t) M,
    //                 .C = 1,
    //                 .S = 1,
    //                 .R = 1,
    //                 .accum = M != 0,
    //                 .core_id = core_id,
    //             });
    //             /* dummy mapping */
    //             _tiles.push_back(std::move(tile));
    //             initialize_instructions(_tiles.back().get(), mapping, kv_idx, q_heads_per_kv, b);
    //         }
    //     }
    
    //     float qk_flops = (2.0f * _seq * _seq * _nh * _dk) / (float) 1e9;
    //     spdlog::info("[Attention] QK {} GFLOPs", qk_flops);
    //     float kv_flops = (2.0f * _seq * _seq * _nh * _dk) / (float) 1e9;
    //     float softmax_flops = 5 * _seq * _seq * _nh / (float) 1e9 * _config.full_precision / _config.precision;
    //         // 5: max, sub, exp, sum, div
    //     float tot_flops = qk_flops + softmax_flops + kv_flops;
    //     float kv_mem = _seq * _dk * _nkvh * 2  * _config.precision / (float) 1e9; //GB
    //     float q_mem = _seq * _dk * _nh * 2 * _config.precision / (float) 1e9; //GB
    //     float total_mem = kv_mem + q_mem;
    //     float compute_time = (qk_flops + kv_flops) / _config.max_systolic_flops(target_core) * 1e3;
    //     compute_time += softmax_flops / _config.max_vector_flops(target_core) * 1e3;
    //     float mem_time = total_mem / _config.max_dram_bandwidth() * 1e3;
    //     float total_time = std::max(compute_time, mem_time);
    //     spdlog::info("[Attention] total {} GFLOPs, {} GB", tot_flops, total_mem);
    //     spdlog::info("[Attention] Theoretical time(ms): {} Compute time: {} Memory time: {}",
    //         total_time, compute_time, mem_time);
    //     spdlog::info("[Attention] QK compute {:.4f}ms Softmax compute {:.4f}ms SV compute {:.4f}ms",
    //         qk_flops / _config.max_systolic_flops(target_core) * 1e3,
    //         softmax_flops / _config.max_vector_flops(target_core) * 1e3,
    //         kv_flops / _config.max_systolic_flops(target_core) * 1e3);
    // }
}

void Attention_NPU::initialize_instructions(Tile* tile, Mapping mapping, uint32_t tile_idx) {

    int q_heads_per_kv = _nh / _nkvh;
    uint32_t sub_batch_size = mapping.tile_in_loop.N;
    if(mapping.total_loop.N < (tile->batch+1) * sub_batch_size){
        sub_batch_size = mapping.total_loop.N - tile->batch * sub_batch_size;
    }
    uint32_t batch_ofs = tile->batch * sub_batch_size;
    uint32_t seq_len = mapping.tile_in_loop.M;
    if(mapping.total_loop.M < (tile->M+1) * seq_len){
        seq_len = mapping.total_loop.M - tile->M * seq_len;
    }
    // uint32_t q_len = mapping.tile_in_loop.M / (_batch_size * _nkvh * q_heads_per_kv );
    uint32_t q_len = _q_len; // mapping.tile_in_loop.M / (_batch_size * _nkvh * q_heads_per_kv );

    addr_type sram_query_base = SPAD_BASE;
    addr_type sram_key_base = sram_query_base + _batch_size * _nh * _dk * _config.precision;
    addr_type sram_value_base = sram_key_base + _batch_size * _nkvh * seq_len * _dk * _config.precision;
    addr_type sram_logit_base = ACCUM_SPAD_BASE;  // for logits


    // Lpad query
    for(int b=0; b<sub_batch_size; b++){
        // uint32_t seq_len = _seq;
        std::vector<uint32_t> query_shape = {_nh, q_len, _dk};
        std::vector<uint32_t> key_shape = {_nkvh, seq_len, _dk};
        // std::vector<uint32_t> value_shape = {_nkvh, seq_len, _dk};
        std::set<addr_type> dram_kv_addrs;    // = _key[req_idx]->get_all_addrs();

        addr_type query_addr = get_operand_addr(_INPUT_OPERAND + (b + batch_ofs) * 3);
        addr_type key_addr = get_operand_addr(_INPUT_OPERAND+ (b + batch_ofs) * 3 + 1);
        addr_type value_addr = get_operand_addr(_INPUT_OPERAND + (b + batch_ofs) * 3 + 2);
        addr_type ouput_addr = get_operand_addr(_OUTPUT_OPERAND + (b + batch_ofs));
        addr_type logits_addr = get_operand_addr(_OUTPUT_OPERAND + (b + batch_ofs)) + _dmodel * _q_len * _config.precision;

        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            addr_type sram_q_ofs = sram_query_base + (b * _nh * _dk * _config.precision) + (kv_head_idx * _dk * _q_len *  q_heads_per_kv *  _config.precision);
            addr_type sram_k_ofs = sram_key_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
            addr_type sram_v_ofs = sram_value_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
            std::set<addr_type> dram_query_addrs;
            std::vector<addr_type> key_addrs;
            // std::vector<addr_type> value_addrs;

            for (int h_ofs = 0; h_ofs < q_heads_per_kv; h_ofs++){
                int h_idx = h_ofs + kv_head_idx * q_heads_per_kv;
                for (int seq_idx = 0; seq_idx < _q_len; seq_idx++) {
                    for (int i = 0; i < _dk; i++) {
                        int q_index = seq_idx;
                        if(q_index >= _q_len) break;
                        std::vector<uint32_t> query_idx = {(uint32_t)(h_idx), (uint32_t)q_index, (uint32_t)i};
                        uint32_t addr = query_addr + make_address(query_idx, query_shape);
                        dram_query_addrs.insert(addr);
                    }
                }
            }

            for(auto addr : dram_query_addrs){
                std::vector<uint32_t> vec = addr2vec(_config, addr);
                // if(vec[0]==0) spdlog::info("que : {}", vec);
                // spdlog::info("que : {}", vec);
            }

            tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                .opcode = Opcode::MOVIN,
                .dest_addr = sram_q_ofs,
                .size = (uint32_t)dram_query_addrs.size(),
                .src_addrs = std::vector<addr_type>(dram_query_addrs.begin(), dram_query_addrs.end()),
                .operand_id = _INPUT_OPERAND,  // query
                .tile_N = (uint32_t)kv_head_idx
            }));
        }
    }

    // Load key
    for(int b=0; b<sub_batch_size; b++){
        // std::vector<uint32_t> query_shape = {_nh, q_len, _dk};
        std::vector<uint32_t> key_shape = {_nkvh, seq_len, _dk};
        // std::vector<uint32_t> value_shape = {_nkvh, seq_len, _dk};
        std::set<addr_type> dram_kv_addrs;    // = _key[req_idx]->get_all_addrs();

        addr_type query_addr = get_operand_addr(_INPUT_OPERAND + (b + batch_ofs) * 3);
        addr_type key_addr = get_operand_addr(_INPUT_OPERAND+ (b + batch_ofs) * 3 + 1);
        addr_type value_addr = get_operand_addr(_INPUT_OPERAND + (b + batch_ofs) * 3 + 2);
        addr_type ouput_addr = get_operand_addr(_OUTPUT_OPERAND + (b + batch_ofs));
        addr_type logits_addr = get_operand_addr(_OUTPUT_OPERAND + (b + batch_ofs)) + _dmodel * _q_len * _config.precision;

        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            addr_type sram_q_ofs = sram_query_base + (b * _nh * _dk * _config.precision) + (kv_head_idx * _dk * _q_len *  q_heads_per_kv *  _config.precision);
            addr_type sram_k_ofs = sram_key_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
            addr_type sram_v_ofs = sram_value_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
            std::set<addr_type> dram_query_addrs;
            std::vector<addr_type> key_addrs;
            // std::vector<addr_type> value_addrs;

            for(int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
                int kv_seq_index = tile->M * seq_len + seq_idx;
                if(kv_seq_index >= _seq) break;
                for(int i = 0; i <_dk; i++) {
                    std::vector<uint32_t> idx = {(uint32_t)(kv_head_idx), (uint32_t)seq_idx, (uint32_t)i};
                    dram_kv_addrs.insert(make_address(idx, key_shape));
                }
            }

            for(auto itr = dram_kv_addrs.begin(); itr != dram_kv_addrs.end(); itr++) {
                key_addrs.push_back(key_addr + *itr);
                std::vector<uint32_t> vec = addr2vec(_config, key_addr + *itr);
                // if(vec[0]==0) spdlog::info("key : {}", vec);
            }

            tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                .opcode = Opcode::MOVIN,
                .dest_addr = sram_k_ofs,
                .size = (uint32_t)key_addrs.size(),
                .src_addrs = key_addrs,
                .operand_id = _INPUT_OPERAND + 1,  // key
                .tile_N = (uint32_t)b
            }));
        }
    }

    // // Load value
    for(int b=0; b<sub_batch_size; b++){
        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            std::vector<addr_type> value_addrs;
            std::set<addr_type> dram_kv_addrs;
            std::vector<uint32_t> value_shape = {_nkvh, seq_len, _dk};
            addr_type value_addr = get_operand_addr(_INPUT_OPERAND + (b + batch_ofs) * 3 + 2);
            addr_type sram_v_ofs = sram_value_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
            for(int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
                int kv_seq_index = tile->M * seq_len + seq_idx;
                if(kv_seq_index >= _seq) break;
                for(int i = 0; i <_dk; i++) {
                    std::vector<uint32_t> idx = {(uint32_t)(kv_head_idx), (uint32_t)seq_idx, (uint32_t)i};
                    dram_kv_addrs.insert(make_address(idx, value_shape));
                }
            }
            for(auto itr = dram_kv_addrs.begin(); itr != dram_kv_addrs.end(); itr++) {
                value_addrs.push_back(value_addr + *itr);
                std::vector<uint32_t> vec = addr2vec(_config, value_addr + *itr);
                // if(vec[0]==0) spdlog::info("val : {}", vec);
            }
            tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                .opcode = Opcode::MOVIN,
                .dest_addr = sram_v_ofs,
                .size = (uint32_t)value_addrs.size(),
                .src_addrs = value_addrs,
                .operand_id = _INPUT_OPERAND + 2,  // value
                .tile_N = (uint32_t)b
            }));
        }
    }

    // GEMV
    for(int b=0; b<sub_batch_size; b++){
        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            // Q*K
            for(int sitr = 0; sitr < seq_len; sitr+=_config.core_config[target_core].core_height) {
                int s_loop = std::min(seq_len - sitr, _config.core_config[target_core].core_height);
                for(int kitr = 0; kitr < _dk; kitr+=_config.core_config[target_core].core_height) {
                    int k_loop = std::min(_dk - kitr, _config.core_config[target_core].core_height);
                    Opcode op = sitr == 0 ? Opcode::GEMM_PRELOAD : Opcode::GEMM;
                    addr_type sram_q_ofs = sram_query_base + (b * _nh * _dk * _config.precision) + (kv_head_idx * _dk * _q_len *  q_heads_per_kv *  _config.precision);
                    addr_type sram_k_ofs = sram_key_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
                    addr_type sram_l_ofs = sram_logit_base + (b * _nh * q_len * seq_len * _dk * _config.precision) + (kv_head_idx * q_heads_per_kv * q_len * seq_len * _config.precision);
                    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                        // .opcode = op,
                        .opcode = Opcode::MAC,
                        .dest_addr = sram_l_ofs,
                        .size =  q_len * _config.precision / _config.dram_req_size,
                        // .compute_size = q_len,
                        .compute_size = _config.core_config[target_core].core_height * _config.core_config[target_core].core_height,
                        .src_addrs = std::vector<addr_type>{sram_q_ofs, sram_k_ofs},
                        .tile_m = static_cast<unsigned int>(s_loop),
                        .tile_k = static_cast<unsigned int>(k_loop),
                        .tile_n = static_cast<unsigned int>(q_len)
                    }));
                }
            }
    //     }
    // }

    

    // for(int b=0; b<batch_size; b++){
    //     for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            for (int h_ofs = 0; h_ofs < q_heads_per_kv; h_ofs++) {
                // Softmax
                // int h_idx = head_idx + h_ofs;
                addr_type sram_q_ofs = sram_query_base + (b * _nh * _dk) + (kv_head_idx * _dk * _q_len *  q_heads_per_kv *  _config.precision);
                addr_type sram_l_ofs = sram_logit_base + (b * _nh * q_len * seq_len * _dk * _config.precision) + (kv_head_idx * q_heads_per_kv * q_len * seq_len * _config.precision);
                addr_type sram_logits_offset = sram_l_ofs + (sub_batch_size * _nh * q_len * seq_len * _config.precision);
                // Softmax (l -> l)
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::ADDTREE,
                    .dest_addr = sram_logits_offset,
                    .size = q_len * seq_len * _config.precision / _config.dram_req_size,
                    .compute_size = seq_len * _config.precision + 1, // 1 for prior max
                    .src_addrs = std::vector<addr_type>{sram_l_ofs},
                    .tile_m = q_len,
                    .src_from_accum = true,
                }));// On chip, compute 𝑚(𝑗) = max(𝑚(𝑗−1),rowmax(S(𝑗))) ∈ R𝐵𝑟
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{ 
                    .opcode = Opcode::ADD,
                    .dest_addr = sram_l_ofs,
                    .size = q_len * seq_len * _config.precision / _config.dram_req_size,
                    .compute_size = q_len * (seq_len + 1) * _config.precision, // 1 for prior max
                    .src_addrs = std::vector<addr_type>{sram_l_ofs, sram_logits_offset},
                    .tile_m = q_len,
                    .src_from_accum = true,
                })); // S(𝑗) −𝑚(𝑗)
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::EXP,
                    .dest_addr = sram_l_ofs,
                    .size = q_len * seq_len * _config.precision / _config.dram_req_size,
                    .compute_size = q_len * (seq_len + 1) * _config.full_precision, // 1 for prior max
                    .src_addrs = std::vector<addr_type>{sram_l_ofs},
                    .tile_m = q_len,
                    .src_from_accum = true,
                })); // P(j) = exp(S(𝑗) −𝑚(𝑗)) , exp(m(j-1) - m(j))
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::ADDTREE,
                    .dest_addr = sram_logits_offset,
                    .size = q_len * seq_len * _config.precision / _config.dram_req_size,
                    .compute_size = seq_len * _config.full_precision,
                    .src_addrs = std::vector<addr_type>{sram_l_ofs},
                    .tile_m = q_len,
                    .src_from_accum = true,
                }));// rowsum(P(𝑗)) ∈ R𝐵𝑟
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::MAC,
                    .dest_addr = sram_logits_offset,
                    .size = q_len * seq_len * _config.precision / _config.dram_req_size,
                    .compute_size = q_len * seq_len * _config.full_precision,
                    .src_addrs = std::vector<addr_type>{sram_logits_offset},
                    .tile_m = q_len,
                    .src_from_accum = true,
                }));  // 𝑒^(𝑖m^(j-1) -m^(j))  +rowsum(P )∈R 
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::DIV,
                    .dest_addr = sram_l_ofs,
                    .size = q_len * _config.precision / _config.dram_req_size,
                    .compute_size = q_len  * _config.full_precision,
                    .src_addrs = std::vector<addr_type>{sram_logits_offset},
                    .tile_m = q_len,
                    .src_from_accum = true,
                })); // diag(exp(m(j-1) - m(j))-1)
                tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                    .opcode = Opcode::MUL,
                    .dest_addr = sram_l_ofs,
                    .size = q_len * seq_len* _config.precision / _config.dram_req_size,
                    .compute_size = q_len * seq_len * _config.full_precision,
                    .src_addrs = std::vector<addr_type>{sram_l_ofs, sram_logits_offset},
                    .tile_m = q_len,
                    .src_from_accum = true,
                })); // diag(exp(m(j-1) - m(j))-1) * O(j-1)
            }
        }
    }

    // S*V
    for(int kitr = 0; kitr < _dk; kitr+=_config.core_config[target_core].core_height) {
        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            for(int b=0; b<sub_batch_size; b++){
                int k_loop = std::min(_dk - kitr, _config.core_config[target_core].core_height);
                for(int sitr = 0; sitr < seq_len; sitr+=_config.core_config[target_core].core_height) {
                int s_loop = std::min(seq_len - sitr, _config.core_config[target_core].core_height);
                    // for (int h_ofs = 0; h_ofs < num_heads; h_ofs++) {
                        // Opcode op = sitr == 0 ? Opcode::GEMM_PRELOAD : Opcode::GEMM;
                        Opcode op = Opcode::MAC;
                        addr_type sram_v_ofs = sram_value_base + (b * _nkvh * _dk * _seq * _config.precision) + (kv_head_idx * _dk * seq_len * _config.precision);
                        addr_type sram_l_ofs = sram_logit_base + (b * _nh * q_len * seq_len * _dk * _config.precision) + (kv_head_idx * q_heads_per_kv * q_len * seq_len * _config.precision);
                        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                            .opcode = op,
                            .dest_addr = sram_l_ofs,
                            .size = q_len * _config.precision / _config.dram_req_size,
                            .compute_size = _config.core_config[target_core].core_height * _config.core_config[target_core].core_height,
                            .src_addrs = std::vector<addr_type>{sram_l_ofs, sram_v_ofs},
                            .tile_m = static_cast<unsigned int>(k_loop),
                            .tile_k = static_cast<unsigned int>(s_loop),
                            .tile_n = static_cast<unsigned int>(q_len),
                            .src_from_accum = true
                        }));
                    // }
                }
            }
        }
    }

    

    // for(int b=0; b<_batch_size; b++){
    //     for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            
    //     }
    // }

    for(int b=0; b<sub_batch_size; b++){
        addr_type ouput_addr = get_operand_addr(_OUTPUT_OPERAND + b);
        std::vector<uint32_t> output_shape = {_q_len, _nh, _dk};
        for(int kv_head_idx=0; kv_head_idx<_nkvh; kv_head_idx++){
            for (int h_ofs = 0; h_ofs < q_heads_per_kv; h_ofs++) {
                addr_type sram_l_ofs = sram_logit_base + (b * _nh * _q_len * seq_len * _dk * _config.precision) + (kv_head_idx * q_heads_per_kv * _q_len * seq_len * _config.precision);
                addr_type sram_logits_offset = sram_l_ofs + (sub_batch_size * _nh * _q_len * seq_len * _config.precision);
                // addr_type sram_l_ofs = sram_logit_base + h_ofs * (q_len * seq_len) * _config.precision;
                // addr_type sram_logits_offset = sram_l_ofs + num_heads * (q_len * seq_len) * _config.precision;
                if(tile->M == mapping.tile_out_loop.M -1) {
                    std::set<addr_type> dram_output_addrs;
                    int h_idx = h_ofs + kv_head_idx * q_heads_per_kv;
                    for (int seq_idx = 0; seq_idx < _q_len; seq_idx++) {
                        for (int i = 0; i < _dk; i++) {
                            int q_index = tile->M * _q_len + seq_idx;
                            if(q_index >= _q_len) break;
                            std::vector<uint32_t> output_idx = {(uint32_t)q_index, (uint32_t)(h_idx), (uint32_t)i};
                            dram_output_addrs.insert(ouput_addr + make_address(output_idx, output_shape)); // Used query_shape intentionally
                        }
                    }
                    for(auto itr = dram_output_addrs.begin(); itr != dram_output_addrs.end(); itr++) {
                        std::vector<uint32_t> vec = addr2vec(_config, *itr);
                        // if(vec[0]==0) spdlog::info("b={}, base={:x}, output : {}", b, ouput_addr, vec);
                        // spdlog::info("b={}, base={:x}, output : {}", b, ouput_addr, vec);
                    }
                    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                        .opcode = Opcode::DIV,
                        .dest_addr = sram_l_ofs,
                        .size = _q_len * _config.precision / _config.dram_req_size,
                        .compute_size = _q_len  * _config.full_precision,
                        .src_addrs = std::vector<addr_type>{sram_logits_offset},
                        .tile_m = q_len,
                        .src_from_accum = true,
                    })); // diag(l(Tc))-1
                    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                        .opcode = Opcode::MUL,
                        .dest_addr = sram_l_ofs,
                        .size = _q_len * _dk * _config.precision / _config.dram_req_size,
                        .compute_size = _q_len * _dk * _config.full_precision,
                        .src_addrs = std::vector<addr_type>{sram_l_ofs, sram_logits_offset},
                        .tile_m = q_len,
                        .src_from_accum = true,
                    })); // diag(l(Tc))-1 * O(Tc)
                    // MOVOUT
                    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
                        .opcode = Opcode::MOVOUT,
                        .dest_addr = sram_l_ofs,
                        .size = (uint32_t)dram_output_addrs.size(),
                        .src_addrs = std::vector<addr_type>(dram_output_addrs.begin(), dram_output_addrs.end()),
                        .operand_id = _OUTPUT_OPERAND,
                    }));
                }
            }
        }
    }
}

void Attention_NPU::temp_calculate_loops(Mapping& mapping) {
    
    uint32_t spad_capacity = _config.core_config[target_core].spad_size KB ;
    uint32_t acc_spad_capacity = _config.core_config[target_core].accum_spad_size KB ;
    // uint32_t batch_size = _batch_size;
    int heads_per_kv = _nh / _nkvh;
    // uint32_t q_len = _q_len;
    uint32_t seq_len = _seq;
    uint32_t q_len = _q_len;
    uint32_t per_query_size = (heads_per_kv * _dk * _config.precision);
    uint32_t spad_size_per_head = per_query_size + heads_per_kv * 2 * seq_len * _dk * _config.precision;
    uint32_t acc_spad_size_per_head = heads_per_kv * seq_len * _config.precision;
    // if(is_prefill){
    //     acc_spad_size_per_head *= seq_len;
    // }

    // M axis
    uint32_t tiles_per_head = std::max(ceil_div(spad_size_per_head - per_query_size, spad_capacity - per_query_size), 
                                        ceil_div(acc_spad_size_per_head, acc_spad_capacity));

    tiles_per_head = 1<<int(ceil(log2(tiles_per_head)));

    spad_size_per_head /= tiles_per_head;
    acc_spad_size_per_head /= tiles_per_head;

    // uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
    // uint32_t total_acc_size_per_head = seq_len * q_len;
    // total_spad_size_per_head *= _config.precision;
    // total_acc_size_per_head *= _config.precision;

    int tile_out_loop = 1;
    _sub_batch = _batch_size;

    if(is_prefill){
        if(tiles_per_head>0){
            _sub_batch = 1;
            q_len = 1;
            seq_len = ceil_div(_seq, tiles_per_head);
            tile_out_loop = _batch_size * _q_len * _nkvh;  // N axis
        }else{
            int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision) / per_query_size;
            int max_q_acc = acc_spad_capacity / ((seq_len * _config.precision ) * heads_per_kv);
            q_len = std::min(q_len, (uint32_t)max_q_acc);
            q_len = std::min(q_len, (uint32_t)max_q_spad);
            tile_out_loop = ceil_div(_q_len, q_len) * _nkvh;
        }
    }else{
        if(tiles_per_head>1){
            _sub_batch = 1;
            q_len = 1;
            seq_len = ceil_div(_seq, tiles_per_head);
            tile_out_loop = _batch_size;
        }else{
            _sub_batch = _batch_size / std::max( ceil_div(_batch_size * spad_size_per_head, spad_capacity), 
                                                ceil_div(_batch_size * acc_spad_size_per_head, acc_spad_capacity));
            q_len = 1;
            tile_out_loop = ceil_div(_batch_size, _sub_batch);
        }
    }

    // spdlog::info("-------------batch-------------");
    // spdlog::info("[Attention] total_spad_size_per_head: {} B", total_spad_size_per_head / (1 MB));
    // spdlog::info("[Attention] total_acc_size_per_head: {} B", total_acc_size_per_head);
    spdlog::info("[Attention] q_len: {}, seq_len: {}, dk: {}, heads per tile {}", q_len, seq_len, _dk, heads_per_kv);
    spdlog::info("[Attention] Spad size {}", _config.core_config[target_core].spad_size KB / 2);
    spdlog::info("[Attention] Accum spad size {}", _config.core_config[target_core].accum_spad_size KB / 2);
    mapping.total_loop.C = _dk;
    mapping.total_loop.M = _seq;
    mapping.tile_out_loop.C = 1;
    mapping.tile_in_loop.C = _dk;
    // mapping.tile_in_loop.N = q_len * heads_per_kv * _nkvh * batch_size;
    mapping.tile_in_loop.N = _sub_batch;
    mapping.tile_in_loop.M = seq_len;
    mapping.tile_out_loop.N = tile_out_loop;
    mapping.total_loop.N = _batch_size;
    mapping.tile_out_loop.M = tiles_per_head;
    spdlog::info("[Attn] Used gemmini gemm mapping: Total N:{} C:{} M:{}, " \
        "Outer N:{} C:{} M:{}, " \
        "Inner N:{} C:{} M:{}",
        mapping.total_loop.N, mapping.total_loop.C, mapping.total_loop.M,
        mapping.tile_out_loop.N, mapping.tile_out_loop.C, mapping.tile_out_loop.M,
        mapping.tile_in_loop.N, mapping.tile_in_loop.C, mapping.tile_in_loop.M
    );
}

void Attention_NPU::calculate_loops(std::vector<Mapping>& mapping) {
    uint32_t spad_capacity = _config.core_config[target_core].spad_size KB / 2;  // unit: byte
    uint32_t acc_spad_capacity = _config.core_config[target_core].accum_spad_size KB / 2;
    int heads_per_kv = _nh / _nkvh;
    uint32_t per_query_size = (heads_per_kv * _dk * _config.precision);
    uint32_t num_tiles = 1;
    
    uint32_t tot_seq = 0;
    uint32_t tot_spad_usage = 0;
    uint32_t tot_accspad_usage = 0;

    // for(int b=0; b<_batch_size; b++){
    //     uint32_t seq_len = _seq[b];
    //     uint32_t q_len = _q_len[b];
    //     tot_seq += seq_len;
    //     tot_spad_usage += per_query_size;
    //     tot_spad_usage += 2 * q_len * seq_len * _dk * _config.precision;
    //     tot_accspad_usage += per_query_size * q_len * seq_len * _config.precision;
    //     if(tot_spad_usage>spad_capacity || tot_accspad_usage>acc_spad_capacity){
    //         num_tiles++;
    //         tot_spad_usage = 0;
    //         tot_accspad_usage = 0;
    //         tot_seq = 0;
    //         div_flag.push_back({b+1, tot_seq});
    //     }
    // }
    // int tile_out_loop = num_tiles;

    // for(int i=0; i<num_tiles; i++){
    //     uint32_t loop = div_flag[i];

    // }

    // uint32_t chunk_idx = 0;
    // std::vector<Mapping> sub_batch;

    // for (int b = 0; b < _batch_size; b++) {
        
    //     int heads_per_kv = _nh / _nkvh;
    //     uint32_t q_len = _q_len[b];
    //     uint32_t seq_len = _seq[b];
    //     uint32_t per_query_size = (heads_per_kv * _dk * _config.precision);
    //     uint32_t tiles_per_head = std::max(ceil_div(seq_len * _config.precision, acc_spad_capacity),
    //                                       ceil_div(2 * seq_len * _dk * _config.precision, 
    //                                                 spad_capacity - per_query_size));
    //     bool fused_tile = std::max(ceil_div(_nkvh * seq_len * _config.precision, acc_spad_capacity),
    //                             ceil_div(_nkvh * 2 * seq_len * _dk * _config.precision, 
    //                                     spad_capacity - _nkvh * per_query_size));

    //     tot_seq += seq_len;
    //     tot_spad_usage += per_query_size;
    //     tot_spad_usage += 2 * q_len * seq_len * _dk * _config.precision;
    //     tot_accspad_usage += per_query_size * q_len * seq_len * _config.precision;

    //     // int tile_out_loop = _nkvh;
    //     if(fused_tile){
    //         if(tiles_per_head > 1) {
    //             q_len = 1;
    //             seq_len = ceil_div(_seq, tiles_per_head);
    //             tile_out_loop = _q_len * _nkvh;
    //         } else {
    //             int max_q_acc = acc_spad_capacity / ((seq_len * _config.precision ) * heads_per_kv);
    //             int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision)
    //                             / per_query_size;
    //             q_len = std::min(q_len, (uint32_t)max_q_acc);
    //             q_len = std::min(q_len, (uint32_t)max_q_spad);
    //             tile_out_loop = ceil_div(_q_len[b], q_len) * _nkvh;
    //         }
    //     }else{
    //         int max_q_acc = acc_spad_capacity / ((_nkvh * seq_len * _config.precision ) * heads_per_kv);
    //         int max_q_spad = (spad_capacity - _nkvh * 2 * seq_len * _dk * _config.precision) / (_nkvh * per_query_size);
    //         q_len = std::min(q_len, (uint32_t)max_q_acc);
    //         q_len = std::min(q_len, (uint32_t)max_q_spad);
    //         tile_out_loop = ceil_div(_q_len[b], q_len);
    //     }


    //     // uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
    //     // uint32_t total_acc_size_per_head = seq_len * q_len;
    //     // total_spad_size_per_head *= _config.precision;
    //     // total_acc_size_per_head *= _config.precision;
    //     // spdlog::info("[Attention] total_spad_size_per_head: {} B", total_spad_size_per_head);
    //     // spdlog::info("[Attention] total_acc_size_per_head: {} B", total_acc_size_per_head);
    //     // spdlog::info("[Attention] q_len: {}, seq_len: {}, dk: {}, heads per tile {}", q_len, seq_len, _dk, heads_per_kv);
    //     // spdlog::info("[Attention] Spad size {}", _config.core_config[target_core].spad_size KB / 2);
    //     // spdlog::info("[Attention] Accum spad size {}", _config.core_config[target_core].accum_spad_size KB / 2);
    //     mapping[b].total_loop.C = _dk;
    //     mapping[b].total_loop.M = _seq;
    //     mapping[b].tile_out_loop.C = 1;
    //     mapping[b].tile_in_loop.C = _dk;
    //     mapping[b].tile_in_loop.N = q_len * heads_per_kv;
    //     mapping[b].tile_in_loop.M = seq_len;
    //     mapping[b].tile_out_loop.N = tile_out_loop;
    //     mapping[b].total_loop.N = mapping.tile_in_loop.N * tile_out_loop;
    //     mapping[b].tile_out_loop.M = ceil_div(mapping.total_loop.M, mapping.tile_in_loop.M);

    //     if(tot_spad_usage>spad_capacity || tot_accspad_usage>acc_spad_capacity){
    //         num_tiles++;
    //         tot_spad_usage = 0;
    //         tot_accspad_usage = 0;
    //         tot_seq = 0;
    //         // div_flag.push_back({b+1, tot_seq});
    //         batch_info.push_back(sub_batch);
    //         sub_batch.clear();
    //         sub_batch.push_back(mapping[b]);
    //     }else{
    //         sub_batch.push_back(mapping[b]);
    //     }
    // }
}

void Attention_NPU::calculate_loops(Mapping& mapping, uint32_t batch_idx) {
    
    uint32_t spad_capacity = _config.core_config[target_core].spad_size KB / 2;  // unit: byte
    uint32_t acc_spad_capacity = _config.core_config[target_core].accum_spad_size KB / 2;
    int heads_per_kv = _nh / _nkvh;
    uint32_t q_len = _q_len;
    uint32_t seq_len = _seq;
    uint32_t per_query_size = (heads_per_kv * _dk * _config.precision);
    uint32_t tiles_per_head = std::max(ceil_div(seq_len * _config.precision, acc_spad_capacity),
                                        ceil_div(2 * seq_len * _dk * _config.precision, 
                                                spad_capacity - per_query_size));
    int tile_out_loop = _nkvh;
    if(tiles_per_head > 1) {
        q_len = 1;
        seq_len = ceil_div(_seq, tiles_per_head);
        tile_out_loop = _seq * _nkvh;
    } else {
        int max_q_acc = acc_spad_capacity / ((seq_len * _config.precision + 2 * 4) * heads_per_kv);
        int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision)
                        / per_query_size;
        q_len = std::min(q_len, (uint32_t)max_q_acc);
        q_len = std::min(q_len, (uint32_t)max_q_spad);
        _blocks_per_head[batch_idx] = ceil_div(_q_len, q_len);
        tile_out_loop = _blocks_per_head[batch_idx] * _nkvh;
    }

    uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
    uint32_t total_acc_size_per_head = seq_len * q_len;
    total_spad_size_per_head *= _config.precision;
    total_acc_size_per_head *= _config.precision;
    spdlog::info("-------------batch[{}]-------------",batch_idx);
    spdlog::info("[Attention] total_spad_size_per_head: {} B", total_spad_size_per_head);
    spdlog::info("[Attention] total_acc_size_per_head: {} B", total_acc_size_per_head);
    spdlog::info("[Attention] q_len: {}, seq_len: {}, dk: {}, heads per tile {}", q_len, seq_len, _dk, heads_per_kv);
    spdlog::info("[Attention] Spad size {}", _config.core_config[target_core].spad_size KB / 2);
    spdlog::info("[Attention] Accum spad size {}", _config.core_config[target_core].accum_spad_size KB / 2);
    mapping.total_loop.C = _dk;
    mapping.total_loop.M = _seq;
    mapping.tile_out_loop.C = 1;
    mapping.tile_in_loop.C = _dk;
    mapping.tile_in_loop.N = q_len * heads_per_kv;
    mapping.tile_in_loop.M = seq_len;
    mapping.tile_out_loop.N = tile_out_loop;
    mapping.total_loop.N = mapping.tile_in_loop.N * tile_out_loop;
    mapping.tile_out_loop.M = ceil_div(mapping.total_loop.M, mapping.tile_in_loop.M);
    
    
}

uint32_t Attention_NPU::sram_size_needed() { return 0; }