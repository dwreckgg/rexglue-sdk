#include "gpu/xenos/null/null_command_processor.h"
#include "gpu/xenos/register_copy.h"

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include <utility>

#include <rex/hash.h>
#include <rex/xenos/state.h>

namespace rex::gpu::null {

NullCommandProcessor::NullCommandProcessor(XenosGraphicsDriverBase* graphics_system,
                                           const TitleInfo& info, IPhysicalMemory& memory,
                                           IPhysicalWriteWatch& watch, IGuestInterrupts& interrupts)
    : CommandProcessor(graphics_system, info, memory, watch, interrupts) {}

NullCommandProcessor::~NullCommandProcessor() = default;

bool NullCommandProcessor::IssueSwap(u32, u32, u32) {
  return false;
}

bool NullCommandProcessor::SetupContext() {
  return true;
}

void NullCommandProcessor::ShutdownContext() {
  shader_cache_.fill({});
  shaders_.clear();
}

void NullCommandProcessor::WriteRegistersFromMem(u32 start_index, u32* base, u32 num_registers) {
  if (!num_registers) {
    return;
  }
  const u32 end_index = start_index + num_registers - 1;
  // Match D3D12/Vulkan bulk-copy fast paths for shader float, bool/loop, and fetch constant ranges.
  if ((start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) &&
       end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_511_W)) ||
      (start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_BOOL_000_031) &&
       end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_LOOP_31)) ||
      (start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) &&
       end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_31_5))) {
    CopyRegistersFromGuest(register_file_->values + start_index, base, num_registers);
    return;
  }
  CommandProcessor::WriteRegistersFromMem(start_index, base, num_registers);
}

Shader* NullCommandProcessor::LoadShader(xenos::ShaderType shader_type, u32 guest_address,
                                         const u32* host_address, u32 dword_count) {
  const u32 head = dword_count ? host_address[0] : 0u;
  const u32 tail = dword_count ? host_address[dword_count - 1] : 0u;
  const size_t idx =
      (((guest_address >> 2) * UINT32_C(0x9E3779B1)) ^ (dword_count * UINT32_C(0x85EBCA77))) &
      (kShaderCacheSlots - 1);
  ShaderCacheSlot& slot = shader_cache_[idx];
  if (slot.shader && slot.guest_address == guest_address && slot.dword_count == dword_count &&
      slot.shader_type == shader_type && slot.head_word == head && slot.tail_word == tail) {
    return slot.shader;
  }
  const u64 hash = XXH3_64bits(host_address, dword_count * sizeof(u32));
  auto [it, inserted] = shaders_.try_emplace(hash);
  if (inserted) {
    it->second = std::make_unique<Shader>(shader_type, hash, host_address, dword_count);
  }
  Shader* const result = it->second.get();
  slot = {guest_address, dword_count, head, tail, shader_type, result};
  return result;
}

bool NullCommandProcessor::IssueDraw(xenos::PrimitiveType, u32, IndexBuffer*, bool) {
  return true;
}

bool NullCommandProcessor::IssueCopy() {
  return true;
}

}  // namespace rex::gpu::null
