/**
 * @file        gpu/xenos/null/null_command_processor.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <memory>
#include <unordered_map>

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/pipeline/shader/shader.h"

namespace rex::gpu::null {

/** Runs PM4, fences, memory and register writes and interrupts. Skips draws, copies and swaps. */
class NullCommandProcessor final : public CommandProcessor {
 public:
  NullCommandProcessor(XenosGraphicsDriverBase* graphics_system, const TitleInfo& info,
                       IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                       IGuestInterrupts& interrupts);
  ~NullCommandProcessor() override;

  bool IssueSwap(u32 frontbuffer_ptr, u32 frontbuffer_width, u32 frontbuffer_height) override;

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;
  void WriteRegistersFromMem(u32 start_index, u32* base, u32 num_registers) override;
  Shader* LoadShader(xenos::ShaderType shader_type, u32 guest_address, const u32* host_address,
                     u32 dword_count) override;
  bool IssueDraw(xenos::PrimitiveType prim_type, u32 index_count, IndexBuffer* index_buffer_info,
                 bool major_mode_explicit) override;
  bool IssueCopy() override;

 private:
  struct ShaderCacheSlot {
    u32 guest_address = UINT32_MAX;
    u32 dword_count = 0;
    u32 head_word = 0;
    u32 tail_word = 0;
    xenos::ShaderType shader_type = xenos::ShaderType::kVertex;
    Shader* shader = nullptr;
  };
  static constexpr size_t kShaderCacheSlots = 2048;
  std::array<ShaderCacheSlot, kShaderCacheSlots> shader_cache_{};
  std::unordered_map<u64, std::unique_ptr<Shader>> shaders_;
};

}  // namespace rex::gpu::null
