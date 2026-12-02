#include "Attention_PIM.h"
#include "../Model.h"
#include "../Tensor.h"
#include "GemmWS.h"
#include "Softmax.h"
#include <cstdint>
#include <random>

Attention_PIM::Attention_PIM(SimulationConfig config, Model* model, 
        std::string name, std::map<std::string, std::string>& attributes, uint32_t target_core)
    :Operation(config, model, name, attributes, target_core) {
    _batch_size = std::stoi(get_attribute("batch_size"));
    // _q_len = std::stoi(get_attribute("num_tokens"));
    _nh = std::stoi(get_attribute("num_heads"));
    _nkvh = std::stoi(get_attribute("num_kv_heads"));
    _dmodel = std::stoi(get_attribute("hidden_size"));
    _dk = _dmodel / _nh;
    _blocks_per_head.resize(_batch_size, 0);
    _max_seq = model->get_max_seq();
    _q_heads_per_kv = _nh / _nkvh; 

    
}



void Attention_PIM::initialize_tiles(MappingTable& mapping_table) {

    _input_shape = get_input(0)->get_dims();
    _q_len = _input_shape[0];
    _seq = get_input(1)->get_dims()[0];
    _query_shape.resize(_batch_size);
    _key_shape.resize(_batch_size);
    _value_shape.resize(_batch_size);

    for(int b=0; b<_batch_size; b++){
        _output_shape =  {_seq, _dmodel};
        auto output_tensor = std::make_unique<Tensor> (
            _id, name_gen(_name, "output"), _output_shape, _config.precision, false);
        _outputs.push_back(output_tensor.get()->get_id());
        _model->add_tensor(std::move(output_tensor));
    }

    Mapping mapping;
    temp_calculate_loops(mapping);

    spdlog::info("Mapping info {}", mapping.to_string());

    int core_id = -1;
    
    for (uint32_t N = 0; N < mapping.tile_out_loop.N; N++) {
        // int kv_idx = N;
        int qlen_offset = mapping.tile_out_loop.N / _nkvh;
        //int head_off = N / qlen_offset * q_heads_per_kv;
        for(int M = 0; M < mapping.tile_out_loop.M; M++) {
            core_id = (core_id + 1) % _config.num_cores;
            // ch_rr = (ch_rr + 1) % _config.dram_channels;
            std::unique_ptr<Tile> tile = std::make_unique<Tile>(Tile{
                .status = Tile::Status::INITIALIZED,
                .optype = get_name(),
                .layer_id = _id,
                .fused_op_id = 0,
                .batch = N,
                .Q = 1,
                .P = 1, 
                .M = 0,
                .C = 1,
                .S = 1,
                .R = 1,
                .accum = 0,
                .core_id = core_id,
                .pim_tile = true
            });
            /* dummy mapping */
            _tiles.push_back(std::move(tile));
            initialize_instructions(_tiles.back().get(), mapping, N);
        }
    }

    float qk_flops = (2.0f * _seq * _seq * _nh * _dk) / (float) 1e9;
    spdlog::info("[Attention] QK {} GFLOPs", qk_flops);
    float kv_flops = (2.0f * _seq * _seq * _nh * _dk) / (float) 1e9;
    float softmax_flops = 5 * _seq * _seq * _nh / (float) 1e9 * _config.full_precision / _config.precision;
        // 5: max, sub, exp, sum, div
    float tot_flops = qk_flops + softmax_flops + kv_flops;
    float kv_mem = _seq * _dk * _nkvh * 2  * _config.precision / (float) 1e9; //GB
    float q_mem = _seq * _dk * _nh * 2 * _config.precision / (float) 1e9; //GB
    float total_mem = kv_mem + q_mem;
    float compute_time = (qk_flops + kv_flops) / _config.max_systolic_flops(target_core) * 1e3;
    compute_time += softmax_flops / _config.max_vector_flops(target_core) * 1e3;
    float mem_time = total_mem / _config.max_dram_bandwidth() * 1e3;
    float total_time = std::max(compute_time, mem_time);
    spdlog::info("[Attention] total {} GFLOPs, {} GB", tot_flops, total_mem);
    spdlog::info("[Attention] Theoretical time(ms): {} Compute time: {} Memory time: {}",
        total_time, compute_time, mem_time);
    spdlog::info("[Attention] QK compute {:.4f}ms Softmax compute {:.4f}ms SV compute {:.4f}ms",
        qk_flops / _config.max_systolic_flops(target_core) * 1e3,
        softmax_flops / _config.max_vector_flops(target_core) * 1e3,
        kv_flops / _config.max_systolic_flops(target_core) * 1e3);
    
    

    // std::map<int, std::vector<std::unique_ptr<Tile>>> core_buckets;
    // while (!_tiles.empty()) {
    //     auto tile = std::move(_tiles.front());
    //     _tiles.pop_front();
    //     core_buckets[tile->core_id].push_back(std::move(tile));
    // }
    // for (int c = 0; c < _config.num_cores; c++) {
    //     if (core_buckets.count(c)) {
    //         std::deque<std::unique_ptr<Tile>> sub_tiles;
    //         std::deque<std::unique_ptr<Instruction>> inst_set;
    //         for (auto& tile : core_buckets[c]) {
    //         }
    //         _tiles.push_back(std::move(set_tiles.front()));
    //     }
    // }
    
    // realloc_tile(_tiles_ch);
    
    
}

void Attention_PIM::initialize_instructions(Tile* tile, Mapping mapping, int batch_ofs) {
    // head_idx # start idx
    // bool attacc = true;
    bool attacc = false;

    uint32_t n_ch = _config.dram_channels / _config.num_cores;
    uint32_t n_pch = _config.dram_org.addr_vec[1];
    uint32_t n_rank = _config.dram_org.addr_vec[2];
    uint32_t n_bg = _config.dram_org.addr_vec[3];
    uint32_t n_bg_per_ch = n_pch * n_rank * n_bg;
    uint32_t n_bk = _config.dram_org.addr_vec[4];
    uint32_t n_col = _config.dram_org.addr_vec[6];
    uint32_t n_mac = 16;
    uint32_t mvsb_buffer_size= 16;
    uint32_t q_heads_per_kv = _q_heads_per_kv; 
    if(!attacc){
        n_mac = n_mac / _q_heads_per_kv;
        mvsb_buffer_size = mvsb_buffer_size / _q_heads_per_kv;
        q_heads_per_kv = 1;
    }
    uint32_t total_kvs = _batch_size * _nkvh;
    uint32_t head_dim = mapping.tile_in_loop.C;
    

    uint32_t sub_batch = mapping.tile_in_loop.N;
    uint32_t seq_len = _seq;
    uint32_t util_chs = sub_batch * _nkvh;

    std::vector<uint32_t> key_base(sub_batch, 0);
    std::vector<uint32_t> value_base(sub_batch, 0);

    // src addr
    _query_base = SPAD_BASE;
    _key_base = _query_base + _batch_size * _nh * head_dim * _config.precision / head_dim;  // q : [1,128] -> [1,1]
    _value_base = _key_base + _batch_size * _nkvh * head_dim * seq_len * _config.precision / head_dim;  // k : [128, seq] -> [1, seq]
    _score_base = _value_base + _batch_size * _nkvh * head_dim * seq_len * _config.precision / seq_len; // v : [128, seq] -> [128, 1]
    _logit_base = ACCUM_SPAD_BASE;                                                          
    _res_base = _logit_base + _batch_size * _nh * seq_len * _config.precision;                        // q*k : [128, seq] -> [1, seq(/16)]

    for(int b=0; b<sub_batch; b++){
        uint32_t batch_idx = b + batch_ofs * sub_batch;
        key_base[b] = get_operand_addr(_INPUT_OPERAND + batch_idx * 3 + 1);
        value_base[b] = get_operand_addr(_INPUT_OPERAND + batch_idx * 3 + 2);
    }
    //////////////////////////////////////////////
    //                                          //
    // step.1 : WRGB - pim-write-to-gemv-buffer //
    //                                          //
    //////////////////////////////////////////////
    std::vector<PimAddr> wrgb_addrs(util_chs);
    for(int b=0; b<sub_batch; b++){
        for(int kv_idx=0; kv_idx<_nkvh; kv_idx++){
            std::vector<addr_type> WRGB_src_per_ch;
            std::vector<addr_type> WRGB_dest_per_ch;
            uint32_t ch = kv_idx + b * _nkvh;
            addr_type sram_q_ofp = _query_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
            if(attacc){
                for(int bk=0; bk<n_bk; bk++){
                    for(int idx=0; idx<(head_dim/(n_bk*n_mac)); idx++){
                        addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,uint32_t(bk),0,uint32_t(idx)});
                        wrgb_addrs[ch].opcodes.push_back(Opcode::PIM_WR_GB);
                        wrgb_addrs[ch].src_addrs.push_back(addr);
                        wrgb_addrs[ch].dest_addrs.push_back(sram_q_ofp);
                        wrgb_addrs[ch].dep_addrs.push_back({});
                    }
                }
            }else{
                for(int bk=0; bk<n_bk; bk++){
                    for(int idx=0; idx<(head_dim/(n_bk*n_mac)); idx++){
                        addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,uint32_t(bk),0,uint32_t(idx)});
                        wrgb_addrs[ch].opcodes.push_back(Opcode::PIM_WR_GB);
                        wrgb_addrs[ch].src_addrs.push_back(addr);
                        wrgb_addrs[ch].dest_addrs.push_back(sram_q_ofp);
                        wrgb_addrs[ch].dep_addrs.push_back({});
                    }
                }
            }
        }
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        .pim_cmd = true,
        .pim_addrs = wrgb_addrs,
        .tile_N = (uint32_t)batch_ofs
    }));
    //////////////////////////////////////////////
    //                                          //
    // step.2 : MACAB - pim-mac-all-bank - key  //
    //                                          //
    //////////////////////////////////////////////                                        
    // * [1, 128]*[128, L] ---(bk),(pch,rank,bg) --> [1, 128/(4*16)]*[128/(4*16, L/16] (* adder tree)  * MVSB : stack 16 output elements
    std::vector<PimAddr> macab_key_addrs(util_chs);
    std::vector<PimAddr> mvsb_key_addrs(util_chs);
    addr_type mvsb_key_dep;
    for(int b=0; b<sub_batch; b++){
        for(int kv_idx=0; kv_idx<_nkvh; kv_idx++){
            uint32_t ch = kv_idx + b * _nkvh;
            for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
                addr_type sram_q_ofp = _query_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
                addr_type sram_l_ofp = _logit_base + (kv_idx * _q_heads_per_kv + b * _nh) * seq_len * _config.precision;
                addr_type sram_r_ofp = _res_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
                if(attacc){
                    uint32_t div_seq = ceil_div(seq_len, n_bg_per_ch);
                    uint32_t div_dim = ceil_div(head_dim, (n_bk*n_mac));
                    for(int _n_idx=0; _n_idx<div_seq; _n_idx+=mvsb_buffer_size){
                        uint32_t mvsb_end = std::min((_n_idx/mvsb_buffer_size + 1) * mvsb_buffer_size, div_seq);
                        uint32_t logit_iter = _n_idx/mvsb_buffer_size;
                        uint32_t partial_l = sram_l_ofp + logit_iter * mvsb_buffer_size * _config.precision;
                        for(int n_idx=_n_idx; n_idx<mvsb_end; n_idx++){
                            for(int k_idx=0; k_idx<div_dim; k_idx++){
                                uint32_t idx = k_idx + n_idx * div_dim;
                                uint32_t col = idx % n_col;
                                uint32_t row = idx / n_col + get_row(_config, _key_base);
                                addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,row,col});
                                macab_key_addrs[ch].opcodes.push_back(Opcode::PIM_MAC_AB);
                                macab_key_addrs[ch].src_addrs.push_back(addr);
                                macab_key_addrs[ch].dest_addrs.push_back(partial_l);
                                if(_n_idx==0){
                                    macab_key_addrs[ch].dep_addrs.push_back({sram_q_ofp});
                                }else{
                                    macab_key_addrs[ch].dep_addrs.push_back({sram_q_ofp, mvsb_key_dep});
                                }
                            }
                            if( n_idx % 16 == 15 || n_idx == div_seq-1 ){
                                for(uint32_t bg_idx=0; bg_idx < n_bg; bg_idx++){
                                    for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
                                        uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch),0,rank_idx,bg_idx,0,0,0});
                                        macab_key_addrs[ch].opcodes.push_back(Opcode::PIM_MV_SB);
                                        macab_key_addrs[ch].src_addrs.push_back(mvsb_addr);
                                        macab_key_addrs[ch].dest_addrs.push_back(sram_r_ofp);
                                        macab_key_addrs[ch].dep_addrs.push_back({partial_l});
                                    }
                                }
                                mvsb_key_dep = sram_r_ofp;
                            }
                        }
                    }
                }
                // * [1, 128]*[128, L] ---(pch,rank,bg,bk)--> [1, 128/(16)]*[128/(16), L/64]  * MVSB : stack 16 outputs
                else{
                    uint32_t div_seq = ceil(seq_len/(n_bg_per_ch*n_bk));
                    uint32_t div_dim = ceil(head_dim/n_mac);
                    for(int _n_idx=0; _n_idx<div_seq; _n_idx+=mvsb_buffer_size){
                        uint32_t mvsb_end = std::min((_n_idx/mvsb_buffer_size + 1) * mvsb_buffer_size, div_seq);
                        uint32_t logit_iter = _n_idx/mvsb_buffer_size;
                        uint32_t partial_l = sram_l_ofp + logit_iter * mvsb_buffer_size * _config.precision;
                        for(int n_idx=_n_idx; n_idx<mvsb_end; n_idx++){
                            for(int k_idx=0; k_idx<div_dim; k_idx++){
                                uint32_t idx = k_idx + n_idx * div_dim;
                                uint32_t col = idx % n_col;
                                uint32_t row = idx / n_col + get_row(_config, _key_base);
                                addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,row,col});
                                macab_key_addrs[ch].opcodes.push_back(Opcode::PIM_MAC_AB);
                                macab_key_addrs[ch].src_addrs.push_back(addr);
                                macab_key_addrs[ch].dest_addrs.push_back(partial_l);
                                if(_n_idx==0){
                                    macab_key_addrs[ch].dep_addrs.push_back({sram_q_ofp});
                                }else{
                                    macab_key_addrs[ch].dep_addrs.push_back({sram_q_ofp, mvsb_key_dep});
                                }
                            }
                            if( n_idx % mvsb_buffer_size == mvsb_buffer_size-1 || n_idx == div_seq-1 ){
                                for(uint32_t bg_idx=0; bg_idx < n_bg; bg_idx++){
                                    for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
                                        uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch),0,rank_idx,bg_idx,0,0,0});
                                        macab_key_addrs[ch].opcodes.push_back(Opcode::PIM_MV_SB);
                                        macab_key_addrs[ch].src_addrs.push_back(mvsb_addr);
                                        macab_key_addrs[ch].dest_addrs.push_back(sram_r_ofp);
                                        macab_key_addrs[ch].dep_addrs.push_back({partial_l});
                                    }
                                }
                                mvsb_key_dep = sram_r_ofp;
                            }
                        }
                    }
                }

            }
        }
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        // .opcode = Opcode::PIM_MAC_AB,
        .pim_cmd = true,
        .pim_addrs = macab_key_addrs,
        .tile_N = (uint32_t)batch_ofs
    }));
    // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
    //     .opcode = Opcode::PIM_MV_SB,
    //     .pim_cmd = true,
    //     .pim_addrs = mvsb_key_addrs,
    //     .tile_N = (uint32_t)batch_ofs
    // }));

    //////////////////////////////////////////////
    //                                          //
    //    step.3 : Softmax - pim-softmax        //
    //                                          //
    //////////////////////////////////////////////
    std::vector<PimAddr> softmax_addrs(util_chs);
    for(int b=0; b<sub_batch; b++){
        for(int kv_idx=0; kv_idx<_nkvh; kv_idx++){
            std::vector<uint32_t> mvsb_res;
            for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
                addr_type sram_r_ofp = _res_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
                mvsb_res.push_back(sram_r_ofp);
            }
            uint32_t ch = kv_idx + b * _nkvh;
            uint32_t addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,0,0});
            softmax_addrs[ch].opcodes.push_back(Opcode::PIM_SFM);
            softmax_addrs[ch].src_addrs.push_back(addr);
            softmax_addrs[ch].dest_addrs.push_back(mvsb_res[0]);
            softmax_addrs[ch].dep_addrs.push_back(std::vector<addr_type>(mvsb_res.begin(), mvsb_res.end()));
        }
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        // .opcode = Opcode::PIM_SFM,
        .pim_cmd = true,
        .pim_addrs = softmax_addrs,
        .tile_N = (uint32_t)batch_ofs
    }));        

    //////////////////////////////////////////////
    //                                          //
    // step.4 : MV_GB - pim-move-to-gemv-buffer //
    //                                          //
    //////////////////////////////////////////////                                    
    std::vector<PimAddr> mvgb_addrs(util_chs);
    for(int b=0; b<sub_batch; b++){
        for(int kv_idx=0; kv_idx<_nkvh; kv_idx++){
            std::vector<addr_type> MVGB_src_per_ch;
            std::vector<addr_type> MVGB_dest_per_ch;
            uint32_t ch = kv_idx + b * _nkvh;
            addr_type sram_s_ofp = _score_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
            addr_type sram_r_ofp = _res_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
            if(attacc){
                uint32_t div_seq = ceil_div(seq_len, (n_bg_per_ch * n_mac));
                for(int rank_idx=0; rank_idx<n_rank; rank_idx++){
                    for(int bg_idx=0; bg_idx < n_bg; bg_idx++){
                        for(int idx=0; idx<div_seq; idx++){
                            uint32_t col = idx % n_col;
                            uint32_t row = idx / n_col + get_row(_config, _value_base);
                            addr_type addr = vec2addr(_config,{uint32_t(ch),0,uint32_t(rank_idx),uint32_t(bg_idx),0 ,row,col});
                            mvgb_addrs[ch].opcodes.push_back(Opcode::PIM_MV_GB);
                            mvgb_addrs[ch].src_addrs.push_back(addr);
                            mvgb_addrs[ch].dest_addrs.push_back(sram_s_ofp);
                            mvgb_addrs[ch].dep_addrs.push_back({sram_r_ofp});
                        }
                    }
                }
            }
            else{
                uint32_t div_seq = ceil(seq_len/n_mac);
                uint32_t div_dim = ceil(head_dim/(n_bg_per_ch * n_bk));
                for(int n_idx=0; n_idx<div_dim; n_idx++){
                    // for(int k_idx=0; k_idx<div_seq; k_idx++){
                        // uint32_t idx = k_idx + n_idx * div_dim;
                        // uint32_t col = idx % n_col;
                        // uint32_t row = idx / n_col + get_row(_config, _key_base);
                        addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,0,0});
                        mvgb_addrs[ch].opcodes.push_back(Opcode::PIM_MV_GB);
                        mvgb_addrs[ch].src_addrs.push_back(addr);
                        mvgb_addrs[ch].dest_addrs.push_back(sram_s_ofp);
                        mvgb_addrs[ch].dep_addrs.push_back({sram_r_ofp});
                    // }
                }
            }
        }
    }

    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        // .opcode = Opcode::PIM_MV_GB,
        .pim_cmd = true,
        .pim_addrs = mvgb_addrs,
        .tile_N = (uint32_t)batch_ofs
    }));

    ///////////////////////////////////////////////
    //                                           //
    // step.5 : MACAB - pim-mac-all-bank - value //
    //                                           //
    ///////////////////////////////////////////////
    // * [1, L]*[L, 128] ---(pch,rank,bg),(bk,n_mac)--> [1, L/16]*[L/16, 128/(4*16)] : (* accumulation)  * MVSB : stack 16 output elements
    std::vector<PimAddr> macab_val_addrs(util_chs);
    std::vector<PimAddr> mvsb_val_addrs(util_chs);
    addr_type mvsb_val_dep;
    for(int b=0; b<sub_batch; b++){
        for(int kv_idx=0; kv_idx<_nkvh; kv_idx++){
            uint32_t ch = kv_idx + b * _nkvh;
            for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
                addr_type sram_s_ofp = _score_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
                addr_type sram_l_ofp = _logit_base + (kv_idx * _q_heads_per_kv + b * _nh) * seq_len * _config.precision;
                addr_type sram_r_ofp = _res_base + (kv_idx * _q_heads_per_kv + b * _nh) * _config.precision;
                if(attacc){
                    uint32_t div_dim = ceil_div(head_dim, (n_bk*n_mac));
                    uint32_t div_seq = ceil_div(seq_len, n_bg_per_ch);
                    for(int n_idx=0; n_idx<div_dim; n_idx++){
                        uint32_t logit_iter = n_idx;
                        uint32_t partial_l = sram_l_ofp + logit_iter * _config.precision;
                        for(int k_idx=0; k_idx<div_seq; k_idx++){
                            uint32_t idx = k_idx + n_idx * div_seq;
                            uint32_t col = idx % n_col;
                            uint32_t row = idx / n_col + get_row(_config, _value_base);
                            addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,row,col});
                            macab_val_addrs[ch].opcodes.push_back(Opcode::PIM_MAC_AB);
                            macab_val_addrs[ch].src_addrs.push_back(addr);
                            macab_val_addrs[ch].dest_addrs.push_back(partial_l);
                            if(n_idx==0){
                                macab_val_addrs[ch].dep_addrs.push_back({sram_s_ofp});
                            }else{
                                macab_val_addrs[ch].dep_addrs.push_back({sram_s_ofp, mvsb_val_dep});
                            }
                        }
                        for(uint32_t bk_idx=0; bk_idx < n_bk; bk_idx++){
                            for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
                                uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch),0,rank_idx,0,bk_idx,0,0});
                                macab_val_addrs[ch].opcodes.push_back(Opcode::PIM_MV_SB);
                                macab_val_addrs[ch].src_addrs.push_back(mvsb_addr);
                                macab_val_addrs[ch].dest_addrs.push_back(sram_r_ofp);
                                macab_val_addrs[ch].dep_addrs.push_back({partial_l});
                            }
                        }
                        mvsb_val_dep = sram_r_ofp;
                    }
                }
                // * [1, L]*[L, 128] ---(n_mac),(pch,rank,bg,bk)--> [1, L/16]*[L/16, 128/(64)] : (* adder tree)  * MVSB : stack 16 output elements
                else{
                    uint32_t div_dim = ceil(head_dim/(n_bg_per_ch*n_bk));
                    uint32_t div_seq = ceil(seq_len/n_mac);
                    for(int n_idx=0; n_idx<div_dim; n_idx++){
                        uint32_t logit_iter = n_idx;
                        uint32_t partial_l = sram_l_ofp + logit_iter * _config.precision;
                        for(int k_idx=0; k_idx<div_seq; k_idx++){
                            uint32_t idx = k_idx + n_idx * div_seq;
                            uint32_t col = idx % n_col;
                            uint32_t row = idx / n_col + get_row(_config, _value_base);
                            addr_type addr = vec2addr(_config,{uint32_t(ch),0,0,0,0,row,col});
                            macab_val_addrs[ch].opcodes.push_back(Opcode::PIM_MAC_AB);
                            macab_val_addrs[ch].src_addrs.push_back(addr);
                            macab_val_addrs[ch].dest_addrs.push_back(partial_l);
                            if(n_idx==0){
                                macab_val_addrs[ch].dep_addrs.push_back({sram_s_ofp});
                            }else{
                                macab_val_addrs[ch].dep_addrs.push_back({sram_s_ofp, mvsb_val_dep});
                            }
                        }
                        for(uint32_t bk_idx=0; bk_idx < n_bk; bk_idx++){
                            for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
                                uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch),0,rank_idx,0,bk_idx,0,0});
                                macab_val_addrs[ch].opcodes.push_back(Opcode::PIM_MV_SB);
                                macab_val_addrs[ch].src_addrs.push_back(mvsb_addr);
                                macab_val_addrs[ch].dest_addrs.push_back(sram_r_ofp);
                                macab_val_addrs[ch].dep_addrs.push_back({partial_l});
                            }
                        }
                        mvsb_val_dep = sram_r_ofp;
                    }
                }
            }
        }
    }
    tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
        // .opcode = Opcode::PIM_MAC_AB,
        .pim_cmd = true,
        .pim_addrs = macab_val_addrs,
        .tile_N = (uint32_t)batch_ofs
    }));
    // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
    //     .opcode = Opcode::PIM_MV_SB,
    //     .pim_cmd = true,
    //     .pim_addrs = mvsb_val_addrs,
    //     .tile_N = (uint32_t)batch_ofs
    // }));

}


// void Attention_PIM::realloc_tile(std::deque<std::unique_ptr<Tile>>& tiles){

//     int TILE_BATCH_SIZE = _config.dram_channels / _nkvh;
//     int tile_idx = 0;
//     std::unique_ptr<Tile> _tile = std::make_unique<Tile>(Tile{
//                     .status = Tile::Status::INITIALIZED,
//                     .optype = get_name(),
//                     .layer_id = _id,
//                     .fused_op_id = 0,
//                     .batch = 0,
//                     .Q = 1,
//                     .P = 1, 
//                     .M = (uint32_t) 0,
//                     .C = 1,
//                     .S = 1,
//                     .R = 1,
//                     .accum = 0,
//                     .core_id = 0,
//                     .pim_tile = true
//                 });
    
//     while(!tiles.empty()){
//         std::deque<std::unique_ptr<Tile>> _tiles_batch;

//         // collect tiles over batch size
//         int batch_end = std::min(TILE_BATCH_SIZE,int(tiles.size()));
//         for(int i=0; i<batch_end;i++){
//             _tiles_batch.push_back(std::move(tiles.front()));
//             tiles.pop_front();
//         }

//         // collect inst over batched tiles
//         while(true){
//             bool pushed = false;
//             std::deque<std::unique_ptr<Instruction>> _inst_batch;

//             for(auto& tile : _tiles_batch){
//                 if(!tile->instructions.empty()){
//                     _inst_batch.push_back(std::move(tile->instructions.front()));
//                     tile->instructions.pop_front();
//                     pushed = true; 
//                 }
//             }
//             if(!pushed){
//                 break;
//             }else{
//                 std::vector<addr_type> collected_addrs;
//                 while(true){
//                     bool pushed_ = false;
//                     for(auto& inst : _inst_batch){
//                         if(!inst->src_addrs.empty()){
//                             collected_addrs.push_back(inst->src_addrs.front());
//                             inst->src_addrs.erase(inst->src_addrs.begin());
//                             pushed_ = true;
//                         }
//                     }
//                     if(!pushed_){
//                         _tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                             .opcode = _inst_batch[0]->opcode,
//                             .dest_addr = 0,
//                             .size = (uint32_t)collected_addrs.size(),
//                             .src_addrs = collected_addrs,
//                             .dep_addrs = {},
//                             .tile_N = (uint32_t)0
//                         }));
//                         break;
//                     }
//                 }
//             }
//         }
//     }
//     addr_type dep = ACCUM_SPAD_BASE;
//     for(auto& inst : _tile->instructions){
//         if(inst->opcode == Opcode::PIM_MAC_AB){
//             dep += 32;
//             inst->dest_addr = dep;
//         }
//         if(inst->opcode == Opcode::PIM_MV_SB){
//             inst->dep_addrs = {dep};
//         }
//     }

//     _tiles.push_back(std::move(_tile));
// }

// void Attention_PIM::initialize_instructions(Tile* tile, Mapping mapping, int kv_head_idx, int q_heads_per_kv, int batch_idx) {
//     // head_idx # start idx

//     uint32_t n_ch = _config.dram_channels / _config.num_cores;
//     uint32_t n_pch = _config.dram_org.addr_vec[1];
//     uint32_t n_rank = _config.dram_org.addr_vec[2];
//     uint32_t n_bg = _config.dram_org.addr_vec[3];
//     uint32_t n_bg_per_ch = n_pch * n_rank * n_bg;
//     uint32_t n_bk = _config.dram_org.addr_vec[4];
//     uint32_t n_col = _config.dram_org.addr_vec[6];
//     uint32_t n_mac = 16;
//     uint32_t buffer_size = 16;
//     uint32_t total_kvs = _batch_size * _nkvh;
//     uint32_t head_dim = mapping.tile_in_loop.C;
//     uint32_t key_base = get_operand_addr(_INPUT_OPERAND+ batch_idx * 3 + 1);
//     // uint32_t max_seq = _config.
//     addr_type value_base = get_operand_addr(_INPUT_OPERAND + batch_idx * 3 + 2);

//     // uint32_t seq_len = mapping.tile_in_loop.M;

    
//     bool attacc = true;
    
//     // num_heads
//     int num_query = _nkvh * q_heads_per_kv;
//     int qlen_offset = mapping.tile_out_loop.N / _nkvh;
//     int q_offset = mapping.tile_out_loop.N % qlen_offset;
//     int mvsb_buffer_size= 16;
//     uint32_t q_len = mapping.tile_in_loop.N / q_heads_per_kv;
//     uint32_t seq_len = mapping.tile_in_loop.M;
//     uint32_t value_offset = ceil_div(q_heads_per_kv, _nkvh);
//     addr_type sram_query_base = SPAD_BASE;
//     addr_type sram_score_base = SPAD_BASE + _dk * q_heads_per_kv * _config.precision;
//     addr_type sram_key_base = sram_query_base + q_len * _dk * q_heads_per_kv * _config.precision;
//     addr_type sram_value_base = sram_key_base + _dk * seq_len * value_offset * _config.precision;
//     addr_type sram_logit_base = ACCUM_SPAD_BASE;  // for logits
//     std::vector<uint32_t> output_shape = {_seq, _nh, _dk};
//     addr_type query_addr = get_operand_addr(_INPUT_OPERAND + batch_idx * 3);
//     addr_type key_addr = get_operand_addr(_INPUT_OPERAND+ batch_idx * 3 + 1);
//     addr_type value_addr = get_operand_addr(_INPUT_OPERAND + batch_idx * 3 + 2);
//     addr_type ouput_addr = get_operand_addr(_OUTPUT_OPERAND + batch_idx * 3);
//     addr_type logits_addr = get_operand_addr(_OUTPUT_OPERAND + batch_idx * 3) + _dmodel * _q_len * _config.precision; // logits addr for scale
//     //int kv_head_idx = head_idx / _nkvh;
//     addr_type sram_k_ofs = sram_key_base + kv_head_idx * (_dk * seq_len) * _config.precision;
//     addr_type sram_v_ofs = sram_value_base + kv_head_idx * (_dk * seq_len) * _config.precision;
//     std::set<addr_type> dram_kv_addrs;    // = _key[req_idx]->get_all_addrs();
//     for(int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
//         int kv_seq_index = tile->M * seq_len + seq_idx;
//         if(kv_seq_index >= _seq) break;
//         for(int i = 0; i <_dk; i++) {
//             std::vector<uint32_t> idx = {(uint32_t)(kv_head_idx), (uint32_t)seq_idx, (uint32_t)i};
//             dram_kv_addrs.insert(make_address(idx, _key_shape));
//         }
//     }

//     std::vector<int> topk_idx;
//     std::vector<addr_type> topk_addrs_indices;
//     uint32_t Topk = std::min((uint32_t)64, seq_len);


//     // while(topk_idx.size() < Topk){
//     //     int idx = rand() % seq_len;

//     //     bool exist = false;
//     //     for(int x: topk_idx){
//     //         if(x == idx){
//     //             exist = true;
//     //             break;
//     //         }
//     //     }
//     //     if(!exist){
//     //         topk_idx.push_back(idx);
//     //     }
//     // }

//     // for(uint32_t idx : topk_idx){
//     //     uint32_t dk_loop = _dk * _config.precision / _config.dram_req_size;
//     //     uint32_t kv_base = idx * dk_loop;
//     //     for(uint32_t i=0; i<dk_loop; i++){
//     //         auto it = dram_kv_addrs.begin();
//     //         uint32_t kv_addr = kv_base + i;
//     //         std::advance(it, kv_addr);
//     //         topk_addrs_indices.push_back(*it);
//     //     }
//     // }
    
    
//     // addr_type sram_q_ofs = sram_query_base + kv_head_idx * q_heads_per_kv * (q_len * _dk) * _config.precision;

//     addr_type sram_q_ofs = sram_query_base + batch_idx * (_nh * _max_seq * _config.precision) +  kv_head_idx * (q_heads_per_kv * _max_seq * _config.precision);
//     // addr_type sram_q_ofs0 = sram_query_base + q_idx * seq_len * _config.precision;
//     addr_type sram_l_ofs = _logit_base + batch_idx * (_nh * _max_seq * _config.precision) +  kv_head_idx * (q_heads_per_kv * _max_seq * _config.precision);
//     addr_type sram_res_ofs = _res_base + batch_idx * (_nh * _max_seq * _config.precision) +  kv_head_idx * (q_heads_per_kv * _max_seq * _config.precision);

//     for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
//         std::vector<addr_type> WRGB_addr;
//         std::vector<addr_type> MVGB_addr;

//         addr_type sram_q_rr;
//         addr_type sram_s_rr;
//         addr_type sram_l_rr;
//         addr_type sram_res_rr;

//         sram_q_rr = sram_q_ofs + q_idx * seq_len * _config.precision;
//         // sram_s_rr = sram_score_base + q_idx * seq_len * _config.precision;
//         sram_l_rr = sram_l_ofs + q_idx * seq_len * _config.precision;
//         sram_res_rr = sram_res_ofs + q_idx * seq_len * _config.precision;

//         // step.1 : WRGB - pim-write-to-gemv-buffer
//         if(attacc){
//             for(int bk=-0; bk<n_bk; bk++){
//                 for(int idx=0; idx<(head_dim/(n_bk*n_mac)); idx++){
//                     addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,uint32_t(bk),0,uint32_t(idx)});
//                     // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     //     .opcode = Opcode::PIM_WR_GB,
//                     //     .dest_addr = sram_q_rr,
//                     //     // .size = uint32_t(ceil(head_dim/n_mac)),
//                     //     .ch = ch_rr,
//                     //     .size = (uint32_t)1,
//                     //     .src_addrs = {addr},
//                     //     .tile_N = (uint32_t)kv_head_idx
//                     // }));
//                     WRGB_addr.push_back(addr);
//                 }
//             }
//         }else{
//             for(int bk=-0; bk<n_bk; bk++){
//                 for(int idx=0; idx<(head_dim/n_bk/n_mac); idx++){
//                     addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,uint32_t(bk),0,uint32_t(idx)});
//                     WRGB_addr.push_back(addr);
//                 }
//             }
//         }
//         // spdlog::info("WRGB[{}]:src_addr={},dest_addr={}",q_idx,WRGB_addr,sram_q_rr);
//         tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//             .opcode = Opcode::PIM_WR_GB,
//             .dest_addr = sram_q_rr,
//             // .size = uint32_t(ceil(head_dim/n_mac)),
//             .size = (uint32_t)WRGB_addr.size(),
//             .src_addrs = WRGB_addr,
//             .tile_N = (uint32_t)kv_head_idx
//         }));
        

//         // step.2 : MACAB - pim-mac-all-bank - key
//         // * [1, 128]*[128, L] ---(bk),(pch,rank,bg)--> [1, 128/(4*16)]*[128/(4*16, L/16] (* adder tree)  * MVSB : stack 16 output elements
//         if(attacc){
//             uint32_t div_seq = ceil(seq_len/n_bg_per_ch);
//             uint32_t div_dim = ceil(head_dim/(n_bk*n_mac));
//             for(int _n_idx=0; _n_idx<div_seq; _n_idx+=mvsb_buffer_size){
//                 std::vector<addr_type> MACAB_key;
//                 std::vector<addr_type> MVSB_key;
//                 addr_type sram_l_ofp = sram_l_rr + _n_idx * buffer_size * _config.precision;
//                 addr_type sram_res_ofp = sram_res_rr + _n_idx * 16 * _config.precision;
//                 // MVSB_key.push_back(sram_l_ofp);
//                 uint32_t mvsb_end = (_n_idx/mvsb_buffer_size + 1) * mvsb_buffer_size;
//                 for(int n_idx=_n_idx; n_idx<mvsb_end; n_idx++){
//                     for(int k_idx=0; k_idx<div_dim; k_idx++){
//                         uint32_t idx = k_idx + (n_idx + _n_idx * div_seq) * div_dim;
//                         uint32_t col = idx % n_col;
//                         uint32_t row = idx / n_col + get_row(_config, key_base);
//                         addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,0,row,col});
//                         // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                         //     .opcode = Opcode::PIM_MAC_AB,
//                         //     .dest_addr = sram_l_ofp,
//                         //     // .size = n_mac,
//                         //     .ch = ch_rr,
//                         //     .size = (uint32_t)1,
//                         //     .src_addrs = {addr},
//                         //     // .dep_addrs = {sram_q_rr},
//                         //     .tile_N = (uint32_t)kv_head_idx
//                         // }));
//                         MACAB_key.push_back(addr);
//                     }
//                     if( n_idx % 16 == 15 || n_idx == div_seq-1 ){
//                         for(uint32_t bg_idx=0; bg_idx < n_bg; bg_idx++){
//                             for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
//                                 uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch_rr),0,rank_idx,bg_idx,0,0,0});
//                                 // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                                 //     .opcode = Opcode::PIM_MV_SB,
//                                 //     .dest_addr = sram_res_ofp,
//                                 //     // .size = n_mac,
//                                 //     .ch = ch_rr,
//                                 //     .size = (uint32_t)1,
//                                 //     .src_addrs = {mvsb_addr},
//                                 //     // .dep_addrs = {sram_l_ofp},
//                                 //     .tile_N = (uint32_t)kv_head_idx
//                                 // }));
//                                 MVSB_key.push_back(mvsb_addr);
//                             }
//                         }
//                     }
//                 }
//                 // spdlog::info("MAC_k[{}]:src_addr={},dest_addr={}",q,MACAB_key,sram_l_rr);
//                 // spdlog::info("MVSB[{}]:src_addr={},dest_addr={}",q,MVSB_key,sram_res_rr);
//                 tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     .opcode = Opcode::PIM_MAC_AB,
//                     .dest_addr = sram_l_ofp,
//                     // .size = n_mac,
//                     .size = (uint32_t)MACAB_key.size(),
//                     .src_addrs = MACAB_key,
//                     .dep_addrs = {sram_q_rr},
//                     .tile_N = (uint32_t)kv_head_idx
//                 }));
//                 tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     .opcode = Opcode::PIM_MV_SB,
//                     .dest_addr = sram_res_ofp,
//                     // .size = n_mac,
//                     .size = (uint32_t)MVSB_key.size(),
//                     .src_addrs = MVSB_key,
//                     .dep_addrs = {sram_l_ofp},
//                     .tile_N = (uint32_t)kv_head_idx
//                 }));
//             }
            
//         }
//         // * [1, 128]*[128, L] ---(pch,rank,bg,bk)--> [1, 128/(16)]*[128/(16), L/64]  * MVSB : stack 16 outputs
//         else{
//             uint32_t div_seq = ceil(seq_len/(n_bg_per_ch*n_bk));
//             uint32_t div_dim = ceil(head_dim/n_mac);
//             for(int head_idx=0; head_idx<q_heads_per_kv; head_idx++){
//                 for(int n_idx=-0; n_idx<div_seq; n_idx++){
//                     for(int k_idx=0; k_idx<div_dim; k_idx++){
//                         uint32_t idx = k_idx + n_idx*ceil(head_dim/n_bk/n_mac);
//                         uint32_t col = idx % n_col;
//                         uint32_t row = idx / n_col + get_row(_config, key_base);
//                         addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,0,row,col});
//                         tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                             .opcode = Opcode::PIM_MAC_AB,
//                             .dest_addr = sram_l_rr,
//                             // .size = n_mac,
//                             .size = 1,
//                             .src_addrs = {addr},
//                             .tile_N = (uint32_t)kv_head_idx
//                         }));
//                         if( n_idx % 16 == 15 || n_idx == div_seq-1 ){
//                             for(uint32_t bg_idx=0; bg_idx < n_bg; bg_idx++){
//                                 for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
//                                     uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch_rr),0,rank_idx,bg_idx,0,0,0});
//                                     tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                                         .opcode = Opcode::PIM_MV_SB,
//                                         .dest_addr = sram_res_rr,
//                                         // .size = n_mac,
//                                         .size = 1,
//                                         .src_addrs = {sram_l_rr, mvsb_addr},
//                                         .tile_N = (uint32_t)kv_head_idx
//                                     }));
//                                 }
//                             }
//                         }
//                     }
//                 }
//             }
//         }
//     }
        

//     // step.3 : Softmax - pim-softmax
//     std::vector<addr_type> mvsb_res_sets;
//     for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
//         addr_type sram_res_rr;
//         sram_res_rr = sram_res_ofs + q_idx * seq_len * _config.precision;
//         uint32_t div_seq = ceil(seq_len/n_bg_per_ch);
//         uint32_t div_dim = ceil(head_dim/(n_bk*n_mac));
//         for(int _n_idx=0; _n_idx<div_seq; _n_idx+=mvsb_buffer_size){
//             addr_type sram_res_ofp = sram_res_rr + _n_idx * 16 * _config.precision;
//             mvsb_res_sets.push_back(sram_res_ofp);
//         }
//     }
//     addr_type softmax_addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,0,0,0});
//     tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//         .opcode = Opcode::PIM_SFM,
//         .dest_addr = sram_logit_base,
//         .ch = ch_rr,
//         .size = 1,
//         .src_addrs = {softmax_addr},
//         // .dep_addrs = mvsb_res_sets,
//         .operand_id = _INPUT_OPERAND,  // query
//         .tile_N = (uint32_t)kv_head_idx
//     }));        
    

//     // step.4 : MV_GB - pim-move-to-gemv-buffer
//     for(int q_idx=0; q_idx<q_heads_per_kv; q_idx++){
//         std::vector<addr_type> WRGB_addr;
//         std::vector<addr_type> MVGB_addr;

//         addr_type sram_q_rr;
//         addr_type sram_s_rr;
//         addr_type sram_l_rr;
//         addr_type sram_res_rr;

//         sram_q_rr = sram_q_ofs + q_idx * seq_len * _config.precision;
//         // sram_s_rr = sram_score_base + q_idx * seq_len * _config.precision;
//         sram_l_rr = sram_l_ofs + q_idx * seq_len * _config.precision;
//         sram_res_rr = sram_res_ofs + q_idx * seq_len * _config.precision;

//         if(attacc){
//             uint32_t div_seq = ceil(seq_len/(n_bg_per_ch * n_mac));
//             for(int rank_idx=0; rank_idx<n_rank; rank_idx++){
//                 for(int bg_idx=0; bg_idx < n_bg; bg_idx++){
//                     for(int idx=0; idx<div_seq; idx++){
//                         uint32_t col = idx % n_col;
//                         uint32_t row = idx / n_col + get_row(_config, value_base);
//                         addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,uint32_t(rank_idx),uint32_t(bg_idx),0 ,row,col});
//                         // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                         //     .opcode = Opcode::PIM_MV_GB,
//                         //     .dest_addr = sram_q_rr,
//                         //     // .size = uint32_t(ceil(head_dim/n_mac)),
//                         //     .ch = ch_rr,
//                         //     .size = (uint32_t)1,
//                         //     .src_addrs = {addr},
//                         //     .tile_N = (uint32_t)kv_head_idx
//                         // }));
//                         MVGB_addr.push_back(addr);
//                     }
//                 }
//             }
//         }
//         else{
//             uint32_t div_seq = ceil(seq_len/n_mac);
//             uint32_t div_dim = ceil(head_dim/(n_bg_per_ch * n_bk));
//             for(int rank_idx=0; rank_idx<n_rank; rank_idx++){
//                 for(int bg_idx=0; bg_idx < n_bg; bg_idx++){
//                     for(int bk_idx=0; bk_idx<div_seq; bk_idx++){
//                         addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,uint32_t(rank_idx),uint32_t(bg_idx),uint32_t(bk_idx),0,0});
//                         MVGB_addr.push_back(addr);
//                     }
//                 }
//             }
//         }
//         // spdlog::info("WVGB[{}]:src_addr={},dest_addr={}",q_idx,MVGB_addr,sram_q_rr);
//         tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//             .opcode = Opcode::PIM_MV_GB,
//             .dest_addr = sram_q_rr,
//             // .size = n_mac,
//             .size = (uint32_t)MVGB_addr.size(),
//             .src_addrs = MVGB_addr,
//             // .dep_addrs = {sram_logit_base},
//             .tile_N = (uint32_t)kv_head_idx
//         }));
        
//         // step.5 : MACAB - pim-mac-all-bank - value
//         // * [1, L]*[L, 128] ---(pch,rank,bg),(bk,n_mac)--> [1, L/16]*[L/16, 128/(4*16)] : (* accumulation)  * MVSB : stack 16 output elements
//         if(attacc){
//             uint32_t div_dim = ceil(head_dim/(n_bk*n_mac));
//             uint32_t div_seq = ceil(seq_len/n_bg_per_ch);
//             for(int n_idx=0; n_idx<div_dim; n_idx++){
//                 std::vector<addr_type> MACAB_val;
//                 std::vector<addr_type> MVSB_val;
//                 addr_type sram_l_ofp = sram_l_rr + n_idx * buffer_size * _config.precision;
//                 addr_type sram_res_ofp = sram_res_rr + n_idx * buffer_size * _config.precision;
//                 // MVSB_val.push_back(sram_l_ofp);
//                 for(int k_idx=0; k_idx<div_seq; k_idx++){
//                     uint32_t idx = k_idx + n_idx * div_seq;
//                     uint32_t col = idx % n_col;
//                     uint32_t row = idx / n_col + get_row(_config, value_base);
//                     addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,0,row,col});
//                     // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     //     .opcode = Opcode::PIM_MAC_AB,
//                     //     .dest_addr = sram_l_ofp,
//                     //     // .size = n_mac,
//                     //     .ch = ch_rr,
//                     //     .size = (uint32_t)1,
//                     //     .src_addrs = {addr},
//                     //     // .dep_addrs = {sram_q_rr},
//                     //     .tile_N = (uint32_t)kv_head_idx
//                     // }));
//                     MACAB_val.push_back(addr);
//                 }
//                 for(uint32_t bk_idx=0; bk_idx < n_bk; bk_idx++){
//                     for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
//                         uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch_rr),0,rank_idx,0,bk_idx,0,0});
//                         // tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                         //     .opcode = Opcode::PIM_MV_SB,
//                         //     .dest_addr = sram_res_ofp,
//                         //     // .size = n_mac,
//                         //     .ch = ch_rr,
//                         //     .size = (uint32_t)1,
//                         //     .src_addrs = {mvsb_addr},
//                         //     // .dep_addrs = {sram_l_ofp},
//                         //     .tile_N = (uint32_t)kv_head_idx
//                         // }));
//                         MVSB_val.push_back(mvsb_addr);
//                     }
//                 }
//                 // spdlog::info("MAC_v[{}]:src_addr={},dest_addr={}",q,MACAB_val,sram_l_rr);
//                 // spdlog::info("MVSB[{}]:src_addr={},dest_addr={}",q,MVSB_val,sram_res_rr);
//                 tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     .opcode = Opcode::PIM_MAC_AB,
//                     .dest_addr = sram_l_ofp,
//                     // .size = n_mac,
//                     .size = (uint32_t)MACAB_val.size(),
//                     .src_addrs = MACAB_val,
//                     .dep_addrs = {sram_q_rr},
//                     .tile_N = (uint32_t)kv_head_idx
//                 }));
//                 tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
//                     .opcode = Opcode::PIM_MV_SB,
//                     .dest_addr = sram_res_ofp,
//                     // .size = n_mac,
//                     .size = (uint32_t)MVSB_val.size(),
//                     .src_addrs = MVSB_val,
//                     .dep_addrs = {sram_l_ofp},
//                     .tile_N = (uint32_t)kv_head_idx
//                 }));
//             }
//         }
//         // * [1, L]*[L, 128] ---(n_mac),(pch,rank,bg,bk)--> [1, L/16]*[L/16, 128/(64)] : (* adder tree)  * MVSB : stack 16 output elements
//         else{
//             uint32_t div_dim = ceil(head_dim/(n_bg_per_ch*n_bk));
//             uint32_t div_seq = ceil(seq_len/n_mac);
//             for(int n_idx=0; n_idx<div_dim; n_idx++){
//                 for(int k_idx=0; k_idx<div_seq; k_idx++){
//                     uint32_t idx = k_idx + n_idx * div_seq;
//                     uint32_t col = idx % n_col;
//                     uint32_t row = idx / n_col + get_row(_config, value_base);
//                     addr_type addr = vec2addr(_config,{uint32_t(ch_rr),0,0,0,0,row,col});
//                 }
//             }
//             for(uint32_t bk_idx=0; bk_idx < n_bk; n_bk++){
//                 for(uint32_t rank_idx=0; rank_idx<n_rank; rank_idx++){
//                     uint32_t mvsb_addr = vec2addr(_config,{uint32_t(ch_rr),0,rank_idx,0,bk_idx,0,0});
//                 }
//             }
//         }
//     }
// }


void Attention_PIM::temp_calculate_loops(Mapping& mapping) {
    spdlog::info("[Attention][dbg] batch={} nkvh={} nh={} dmodel={} dram_ch={}",
                 _batch_size, _nkvh, _nh, _dmodel, _config.dram_channels);
    
    uint32_t spad_capacity = _config.core_config[target_core].spad_size KB ;  // unit: byte
    uint32_t acc_spad_capacity = _config.core_config[target_core].accum_spad_size KB ;
    uint32_t batch_size = _batch_size;
    int heads_per_kv = _nh / _nkvh;
    uint32_t q_len = _q_len;
    uint32_t seq_len = _seq;
    uint32_t per_query_size = (heads_per_kv * _dk * _config.precision);
    uint32_t tiles_per_head = std::max(ceil_div(batch_size * heads_per_kv * seq_len * _config.precision, acc_spad_capacity),
                                        ceil_div(batch_size * heads_per_kv * 2 * seq_len * _dk * _config.precision, 
                                                spad_capacity - per_query_size));
    if(tiles_per_head % 2 != 0){
        tiles_per_head = 1<<int(ceil(log2(tiles_per_head)));
    }
    
    int tile_out_loop = ceil_div(_batch_size * _nkvh , _config.dram_channels );

    // if(tiles_per_head > 1) {
    //     q_len = 1;
    //     seq_len = ceil_div(_seq, tiles_per_head);
    //     tile_out_loop = _seq * _nkvh;
    // } else {
    //     int max_q_acc = acc_spad_capacity / ((seq_len * _config.precision + 2 * 4) * heads_per_kv);
    //     int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision)
    //                     / per_query_size;
    //     q_len = std::min(q_len, (uint32_t)max_q_acc);
    //     q_len = std::min(q_len, (uint32_t)max_q_spad);
    //     // tile_out_loop = ceil_div(_q_len, q_len);
    // }



    uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
    uint32_t total_acc_size_per_head = seq_len * q_len;
    total_spad_size_per_head *= _config.precision;
    total_acc_size_per_head *= _config.precision;
    // spdlog::info("-------------batch-------------");
    spdlog::info("[Attention] total_spad_size_per_head: {} B", total_spad_size_per_head);
    spdlog::info("[Attention] total_acc_size_per_head: {} B", total_acc_size_per_head);
    spdlog::info("[Attention] q_len: {}, seq_len: {}, dk: {}, heads per tile {}", q_len, seq_len, _dk, heads_per_kv);
    spdlog::info("[Attention] Spad size {}", _config.core_config[target_core].spad_size KB / 2);
    spdlog::info("[Attention] Accum spad size {}", _config.core_config[target_core].accum_spad_size KB / 2);
    mapping.total_loop.C = _dk;
    mapping.total_loop.M = _seq;
    mapping.tile_out_loop.C = 1;
    mapping.tile_in_loop.C = _dk;
    // mapping.tile_in_loop.N = q_len * heads_per_kv * _nkvh * batch_size;
    mapping.tile_in_loop.N = _batch_size / tile_out_loop;
    mapping.tile_in_loop.M = seq_len;
    mapping.tile_out_loop.N = tile_out_loop;
    mapping.total_loop.N = mapping.tile_in_loop.N * tile_out_loop;
    mapping.tile_out_loop.M = ceil_div(mapping.total_loop.M, mapping.tile_in_loop.M);
    spdlog::info("[Attn] Used gemmini gemm mapping: Total N:{} C:{} M:{}, " \
        "Outer N:{} C:{} M:{}, " \
        "Inner N:{} C:{} M:{}",
        mapping.total_loop.N, mapping.total_loop.C, mapping.total_loop.M,
        mapping.tile_out_loop.N, mapping.tile_out_loop.C, mapping.tile_out_loop.M,
        mapping.tile_in_loop.N, mapping.tile_in_loop.C, mapping.tile_in_loop.M
    );
}


void Attention_PIM::calculate_loops() {
    for (int i = 0; i < _batch_size; i++) {
        uint32_t spad_capacity = _config.core_config[target_core].spad_size KB / 2;  // unit: byte
        uint32_t acc_spad_capacity = _config.core_config[target_core].accum_spad_size KB / 2;
        int heads_per_kv = _nh / _nkvh;
        uint32_t q_len = _q_len;
        uint32_t seq_len = _seq;

        uint32_t tiles_per_head = std::max(ceil_div(seq_len * _config.precision, acc_spad_capacity),
                                          ceil_div(2 * seq_len * _dk * _config.precision, 
                                                    spad_capacity - heads_per_kv * _dk * _config.precision));
        if(tiles_per_head > 1) {
            q_len = 1;
            seq_len = ceil_div(_seq, tiles_per_head);
        } else {
            int max_q_acc = acc_spad_capacity / (seq_len * _config.precision);
            int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision) / (heads_per_kv * _dk * _config.precision);
            q_len = std::min(q_len, (uint32_t)max_q_acc);
            q_len = std::min(q_len, (uint32_t)max_q_spad);
        }

        uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
        uint32_t total_acc_size_per_head = seq_len * q_len;
        total_spad_size_per_head *= _config.precision;
        total_acc_size_per_head *= _config.precision;
        spdlog::info("[Attention] total_spad_size_per_head: {}", total_spad_size_per_head);
        spdlog::info("[Attention] total_acc_size_per_head: {}", total_acc_size_per_head);
        spdlog::info("[Attention] q_len: {}, seq_len: {}, dk: {}", q_len, seq_len, _dk);
        spdlog::info("[Attention] Spad size {}", _config.core_config[target_core].spad_size KB / 2);
        _heads_per_tile.push_back(heads_per_kv);
    }
}

void Attention_PIM::calculate_loops(Mapping& mapping) {
    for (int i = 0; i < _batch_size; i++) {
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
            tile_out_loop = _q_len * _nkvh;
        } else {
            int max_q_acc = acc_spad_capacity / ((seq_len * _config.precision + 2 * 4) * heads_per_kv);
            int max_q_spad = (spad_capacity - 2* seq_len * _dk * _config.precision)
                            / per_query_size;
            q_len = std::min(q_len, (uint32_t)max_q_acc);
            q_len = std::min(q_len, (uint32_t)max_q_spad);
            tile_out_loop = ceil_div(_q_len, q_len) * _nkvh;
        }

        uint32_t total_spad_size_per_head = 2 * seq_len * _dk +  heads_per_kv * q_len * _dk;
        uint32_t total_acc_size_per_head = seq_len * q_len;
        total_spad_size_per_head *= _config.precision;
        total_acc_size_per_head *= _config.precision;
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
}

void Attention_PIM::calculate_loops(Mapping& mapping, uint32_t batch_idx) {
    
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
        tile_out_loop = seq_len * _nkvh;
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

uint32_t Attention_PIM::sram_size_needed() { return 0; }

