/**
 * @file        netplay/file_overlay.h
 * @brief       Virtual file overlay installation for archive replacement (AFS overlays)
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>

#include <rex/filesystem/file_system.h>
#include <rex/module.h>
#include <rex/result.h>
#include <rex/types.h>

namespace rex::netplay {

/** Read-only byte source served by an installed VFS file overlay. */
class IFileOverlaySource {
 public:
  virtual ~IFileOverlaySource() = default;

  /** Total byte size reported by the replaced file node. */
  [[nodiscard]] virtual u64 Size() const = 0;

  /** Reads `count` bytes starting at `offset` into `dst`. Returns false on I/O error. */
  [[nodiscard]] virtual bool Read(u64 offset, u8* dst, size_t count) const = 0;

  /** Optional notification invoked on each successful read at `offset`. */
  virtual void NoteRead(u64 /*offset*/) {}
};

/**
 * Replaces an existing file node in an IFileSystem mount tree with an in-process overlay source.
 * Served by `rexfilesystem` and queried via `REX_INTERFACE(rex::netplay::IFileOverlay)`.
 */
REX_DECLARE_INTERFACE(IFileOverlay, 1)
  [[nodiscard]] virtual Result<void> ReplaceFile(
      filesystem::IFileSystem& fs, std::string_view path,
      std::shared_ptr<IFileOverlaySource> source) = 0;
};

}  // namespace rex::netplay
