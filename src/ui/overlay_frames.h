/**
 * @file        ui/overlay_frames.h
 * @brief       Hands ImGui frames from the UI thread to the thread that presents
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <imgui.h>

#include <rex/types.h>
#include <rex/utility.h>

namespace rex::ui {

/**
 * Copies of finished ImGui frames, so that one thread draws a frame while another builds the next.
 *
 * The UI thread calls Publish, Clear and Reset. One other thread at a time calls Acquire. Each side
 * owns a frame of its own and a third one waits between them, so the lock is held for a swap only
 * and neither side waits for the other's work.
 *
 * A frame refers to nothing of the ImGui context. Its draw commands name textures of this object,
 * which the drawing side owns. A request ImGui makes for a texture is copied with its pixels and
 * answered at once. It reaches the drawing side even when no one draws the frame it came with.
 *
 * Acquire and the frame it returns allocate nothing through ImGui, whose allocator touches the
 * current context.
 */
class OverlayFrames final : public rex::NonCopyable {
 public:
  OverlayFrames();
  ~OverlayFrames();

  /**
   * Copies a frame and takes over its texture requests. UI thread only.
   *
   * @param draw_data The frame, not used after the call. The textures it lists have no request
   * left.
   */
  void Publish(const ImDrawData& draw_data);

  /** Drops the frames not drawn yet, so that Acquire returns null until the next Publish. */
  void Clear();

  /** Clears, and requests the destruction of every texture. For the end of the ImGui context. */
  void Reset();

  /**
   * Returns the newest frame, which is the one of the last call when nothing was published since.
   *
   * @return The frame, valid until the next Acquire, or null when there is none to draw.
   */
  ImDrawData* Acquire();

 private:
  /** A texture as the drawing side sees it. Only that side reads or writes it. */
  struct Texture {
    Texture();
    ~Texture();

    ImTextureData data;
    std::vector<u8> pixels;
  };

  /** What the drawing side does to a texture before it draws. */
  struct Request {
    Texture* texture = nullptr;
    /** Set when the request is the first one of the texture. */
    std::unique_ptr<Texture> created;
    bool destroy = false;
    ImTextureFormat format = ImTextureFormat_RGBA32;
    i32 width = 0;
    i32 height = 0;
    i32 bytes_per_pixel = 0;
    std::vector<u8> pixels;
  };

  struct Frame {
    bool drawable = false;
    ImDrawData data;
    /** As many as the largest frame so far, the buffers are used again. */
    std::vector<std::unique_ptr<ImDrawList>> lists;
  };

  void CopyTextures(const ImDrawData& draw_data);
  void CopyLists(const ImDrawData& draw_data, Frame& frame) const;
  void RequestDestroy(Texture* texture);
  void Apply(std::vector<Request>& requests);

  /** UI thread. The textures ImGui uses. The values are only names here. */
  std::unordered_map<const ImTextureData*, Texture*> live_;
  std::vector<Request> new_requests_;
  std::unique_ptr<Frame> back_;

  std::mutex mutex_;
  std::unique_ptr<Frame> ready_;
  bool ready_is_new_ = false;
  std::vector<Request> requests_;

  /** Drawing side. */
  std::unique_ptr<Frame> front_;
  std::vector<Request> taken_requests_;
  std::vector<std::unique_ptr<Texture>> textures_;
  std::vector<ImTextureData*> texture_list_;
  /** A view of texture_list_, as ImDrawData takes an ImVector. */
  ImVector<ImTextureData*> texture_view_;
};

}  // namespace rex::ui
