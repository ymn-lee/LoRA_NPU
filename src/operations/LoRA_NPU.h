#pragma once
#include "LoRA.h"

class LoRA_NPU : public LoRA{
    public:
    using LoRA::LoRA;
    protected: 
    virtual void initialize_instructions(Tile* tile, Mapping mapping) override;

};