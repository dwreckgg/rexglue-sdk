#include "ui/overlay_frames.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <utility>

namespace rex::ui {

namespace {

/** Any value but ImTextureID_Invalid. ImGui only asks whether the texture has one. */
constexpr ImTextureID kAnsweredTexID = 1;

/** Copies without the free and the allocation of ImVector's assignment. */
template <typename T>
void CopyVector(const ImVector<T>& from, ImVector<T>& to) {
  to.resize(from.Size);
  if (from.Size != 0) {
    std::memcpy(to.Data, from.Data, static_cast<size_t>(from.Size) * sizeof(T));
  }
}

}  // namespace

OverlayFrames::Texture::Texture() {
  // Without this ImTextureData turns a finished destruction into a request for a new texture.
  data.WantDestroyNextFrame = true;
}

OverlayFrames::Texture::~Texture() {
  // The pixels are the vector's, not ImGui's to free.
  data.Pixels = nullptr;
}

OverlayFrames::OverlayFrames()
    : back_(std::make_unique<Frame>()),
      ready_(std::make_unique<Frame>()),
      front_(std::make_unique<Frame>()) {}

OverlayFrames::~OverlayFrames() {
  texture_view_.Data = nullptr;
  texture_view_.Size = texture_view_.Capacity = 0;
}

void OverlayFrames::Publish(const ImDrawData& draw_data) {
  CopyTextures(draw_data);
  CopyLists(draw_data, *back_);
  std::lock_guard lock(mutex_);
  std::ranges::move(new_requests_, std::back_inserter(requests_));
  new_requests_.clear();
  std::swap(back_, ready_);
  ready_is_new_ = true;
}

void OverlayFrames::Clear() {
  std::lock_guard lock(mutex_);
  ready_->drawable = false;
  ready_is_new_ = true;
}

void OverlayFrames::Reset() {
  for (const auto& [texture, copy] : live_) {
    RequestDestroy(copy);
  }
  live_.clear();
  std::lock_guard lock(mutex_);
  std::ranges::move(new_requests_, std::back_inserter(requests_));
  new_requests_.clear();
  ready_->drawable = false;
  ready_is_new_ = true;
}

void OverlayFrames::RequestDestroy(Texture* texture) {
  Request request;
  request.texture = texture;
  request.destroy = true;
  new_requests_.push_back(std::move(request));
}

void OverlayFrames::CopyTextures(const ImDrawData& draw_data) {
  static const ImVector<ImTextureData*> kNone;
  const ImVector<ImTextureData*>& list = draw_data.Textures ? *draw_data.Textures : kNone;
  // A texture its owner dropped leaves the list without a request.
  std::erase_if(live_, [&](const auto& entry) {
    if (std::ranges::find(list, entry.first) != list.end()) {
      return false;
    }
    RequestDestroy(entry.second);
    return true;
  });
  for (ImTextureData* texture : list) {
    const auto found = live_.find(texture);
    if (texture->Status == ImTextureStatus_WantDestroy) {
      if (found != live_.end()) {
        RequestDestroy(found->second);
        live_.erase(found);
      }
      texture->SetTexID(ImTextureID_Invalid);
      texture->SetStatus(ImTextureStatus_Destroyed);
      continue;
    }
    if (texture->Status != ImTextureStatus_WantCreate &&
        texture->Status != ImTextureStatus_WantUpdates) {
      continue;
    }
    if (!texture->Pixels) {
      continue;
    }
    Request request;
    if (found != live_.end() && texture->Status == ImTextureStatus_WantUpdates) {
      request.texture = found->second;
    } else {
      if (found != live_.end()) {
        // Another texture at the address of one that went away.
        RequestDestroy(found->second);
      }
      request.created = std::make_unique<Texture>();
      request.texture = request.created.get();
      live_[texture] = request.texture;
    }
    request.format = texture->Format;
    request.width = texture->Width;
    request.height = texture->Height;
    request.bytes_per_pixel = texture->BytesPerPixel;
    request.pixels.assign(texture->Pixels, texture->Pixels + texture->GetSizeInBytes());
    new_requests_.push_back(std::move(request));
    texture->SetTexID(kAnsweredTexID);
    texture->SetStatus(ImTextureStatus_OK);
  }
}

void OverlayFrames::CopyLists(const ImDrawData& draw_data, Frame& frame) const {
  const size_t count = static_cast<size_t>(draw_data.CmdLists.Size);
  while (frame.lists.size() < count) {
    frame.lists.push_back(std::make_unique<ImDrawList>(nullptr));
  }
  frame.data.CmdLists.resize(0);
  for (size_t i = 0; i < count; ++i) {
    const ImDrawList& from = *draw_data.CmdLists[static_cast<int>(i)];
    ImDrawList& to = *frame.lists[i];
    CopyVector(from.CmdBuffer, to.CmdBuffer);
    CopyVector(from.IdxBuffer, to.IdxBuffer);
    CopyVector(from.VtxBuffer, to.VtxBuffer);
    to.Flags = from.Flags;
    for (ImDrawCmd& cmd : to.CmdBuffer) {
      if (cmd.UserCallback) {
        // Nothing keeps what a callback points to alive until the frame is drawn.
        cmd.UserCallback = nullptr;
        cmd.UserCallbackData = nullptr;
        cmd.ElemCount = 0;
      }
      if (const ImTextureData* texture = cmd.TexRef._TexData) {
        const auto found = live_.find(texture);
        cmd.TexRef._TexData = found != live_.end() ? &found->second->data : nullptr;
        cmd.TexRef._TexID = ImTextureID_Invalid;
      }
    }
    frame.data.CmdLists.push_back(&to);
  }
  frame.data.Valid = true;
  frame.data.CmdListsCount = draw_data.CmdListsCount;
  frame.data.TotalIdxCount = draw_data.TotalIdxCount;
  frame.data.TotalVtxCount = draw_data.TotalVtxCount;
  frame.data.DisplayPos = draw_data.DisplayPos;
  frame.data.DisplaySize = draw_data.DisplaySize;
  frame.data.FramebufferScale = draw_data.FramebufferScale;
  frame.data.OwnerViewport = nullptr;
  frame.data.Textures = nullptr;
  frame.drawable = true;
}

void OverlayFrames::Apply(std::vector<Request>& requests) {
  for (Request& request : requests) {
    if (request.created) {
      textures_.push_back(std::move(request.created));
    }
    Texture& texture = *request.texture;
    ImTextureData& data = texture.data;
    if (request.destroy) {
      data.SetStatus(ImTextureStatus_WantDestroy);
      continue;
    }
    texture.pixels = std::move(request.pixels);
    data.Format = request.format;
    data.Width = request.width;
    data.Height = request.height;
    data.BytesPerPixel = request.bytes_per_pixel;
    data.Pixels = texture.pixels.data();
    data.SetStatus(data.TexID == ImTextureID_Invalid ? ImTextureStatus_WantCreate
                                                     : ImTextureStatus_WantUpdates);
  }
  requests.clear();
}

ImDrawData* OverlayFrames::Acquire() {
  {
    std::lock_guard lock(mutex_);
    if (ready_is_new_) {
      std::swap(front_, ready_);
      ready_is_new_ = false;
      // The frame given back was drawn or is older than the front one.
      ready_->drawable = false;
    }
    std::swap(taken_requests_, requests_);
  }
  std::erase_if(textures_, [](const std::unique_ptr<Texture>& texture) {
    return texture->data.Status == ImTextureStatus_Destroyed;
  });
  Apply(taken_requests_);
  if (!front_->drawable) {
    return nullptr;
  }
  texture_list_.clear();
  for (const std::unique_ptr<Texture>& texture : textures_) {
    if (texture->data.Status == ImTextureStatus_OK) {
      // The renderer has its own copy now.
      texture->data.Pixels = nullptr;
      std::vector<u8>().swap(texture->pixels);
    }
    texture_list_.push_back(&texture->data);
  }
  texture_view_.Data = texture_list_.data();
  texture_view_.Size = texture_view_.Capacity = static_cast<int>(texture_list_.size());
  front_->data.Textures = &texture_view_;
  return &front_->data;
}

}  // namespace rex::ui
