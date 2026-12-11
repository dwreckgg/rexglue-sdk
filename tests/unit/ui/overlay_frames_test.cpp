/**
 * @file        tests/unit/ui/overlay_frames_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <imgui.h>

#include <rex/overlay_renderer.h>
#include <rex/platform/process.h>
#include <rex/ui/dialog.h>
#include <rex/ui/ui_event.h>
#include <rex/ui/ui_system.h>

#include "gpu/xenos/host/imgui_overlay.h"
#include "ui/overlay_frames.h"
#include "ui_harness.h"

using rex::ui::OverlayFrames;

namespace {

/** A frame as ImGui leaves it, made by hand. */
struct HandFrame {
  HandFrame() { data.Textures = &textures; }

  /** One list of vertices and one command, all marked with the value. */
  void Fill(int vertices, ImU32 mark, ImTextureData* texture) {
    list.VtxBuffer.resize(0);
    list.IdxBuffer.resize(0);
    list.CmdBuffer.resize(0);
    for (int i = 0; i < vertices; ++i) {
      list.VtxBuffer.push_back(
          ImDrawVert{.pos = ImVec2(1.0f, 2.0f), .uv = ImVec2(0.0f, 0.0f), .col = mark});
      list.IdxBuffer.push_back(static_cast<ImDrawIdx>(mark & 0xFF));
    }
    ImDrawCmd cmd;
    cmd.ElemCount = static_cast<unsigned int>(vertices);
    if (texture) {
      cmd.TexRef = texture->GetTexRef();
    }
    list.CmdBuffer.push_back(cmd);
    data.CmdLists.resize(0);
    data.CmdLists.push_back(&list);
    data.CmdListsCount = 1;
    data.TotalVtxCount = data.TotalIdxCount = vertices;
    data.DisplaySize = ImVec2(static_cast<float>(mark), 100.0f);
    data.Valid = true;
  }

  ImDrawList list{nullptr};
  ImVector<ImTextureData*> textures;
  ImDrawData data;
};

void Request(ImTextureData& texture, int width, int height, unsigned char value) {
  if (!texture.Pixels) {
    texture.Create(ImTextureFormat_RGBA32, width, height);
    texture.SetStatus(ImTextureStatus_WantCreate);
  } else {
    texture.SetStatus(ImTextureStatus_WantUpdates);
  }
  std::memset(texture.Pixels, value, static_cast<size_t>(texture.GetSizeInBytes()));
}

/** Answers the requests like a renderer. */
void Serve(ImDrawData& data) {
  for (ImTextureData* texture : *data.Textures) {
    if (texture->Status == ImTextureStatus_WantDestroy) {
      texture->SetTexID(ImTextureID_Invalid);
      texture->SetStatus(ImTextureStatus_Destroyed);
    } else if (texture->Status != ImTextureStatus_OK) {
      texture->SetTexID(static_cast<ImTextureID>(77));
      texture->SetStatus(ImTextureStatus_OK);
    }
  }
}

}  // namespace

REX_TEST_CASE("there is no overlay frame before the first one", "[ui][overlay_frames]") {
  OverlayFrames frames;
  CHECK(frames.Acquire() == nullptr);
}

REX_TEST_CASE("an overlay frame is a copy that does not change", "[ui][overlay_frames]") {
  OverlayFrames frames;
  ImTextureData texture;
  Request(texture, 4, 2, 0xAB);
  auto frame = std::make_unique<HandFrame>();
  frame->textures.push_back(&texture);
  frame->Fill(6, 7, &texture);
  frame->data.DisplayPos = ImVec2(3.0f, 4.0f);
  frame->data.FramebufferScale = ImVec2(2.0f, 2.0f);
  frame->list.CmdBuffer[0].ClipRect = ImVec4(1.0f, 2.0f, 3.0f, 4.0f);
  frames.Publish(frame->data);
  const ImDrawVert* source = frame->list.VtxBuffer.Data;
  frame->Fill(2, 9, &texture);
  std::memset(texture.Pixels, 0, static_cast<size_t>(texture.GetSizeInBytes()));
  frame.reset();

  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(drawn->Valid);
  CHECK(drawn->DisplaySize.x == 7.0f);
  CHECK(drawn->DisplayPos.y == 4.0f);
  CHECK(drawn->FramebufferScale.x == 2.0f);
  CHECK(drawn->TotalVtxCount == 6);
  CHECK(drawn->TotalIdxCount == 6);
  REQUIRE(drawn->CmdListsCount == 1);
  REQUIRE(drawn->CmdLists.Size == 1);
  const ImDrawList& list = *drawn->CmdLists[0];
  REQUIRE(list.VtxBuffer.Size == 6);
  CHECK(list.VtxBuffer.Data != source);
  CHECK(list.VtxBuffer[5].col == 7);
  REQUIRE(list.IdxBuffer.Size == 6);
  CHECK(list.IdxBuffer[5] == 7);
  REQUIRE(list.CmdBuffer.Size == 1);
  CHECK(list.CmdBuffer[0].ElemCount == 6);
  CHECK(list.CmdBuffer[0].ClipRect.w == 4.0f);

  REQUIRE(drawn->Textures != nullptr);
  REQUIRE(drawn->Textures->Size == 1);
  const ImTextureData& copy = *(*drawn->Textures)[0];
  CHECK(&copy != &texture);
  CHECK(list.CmdBuffer[0].TexRef._TexData == &copy);
  CHECK(copy.Status == ImTextureStatus_WantCreate);
  CHECK(copy.Width == 4);
  CHECK(copy.Height == 2);
  CHECK(copy.Pixels[0] == 0xAB);
  CHECK(copy.Pixels[4 * 2 * 4 - 1] == 0xAB);
}

REX_TEST_CASE("ImGui's texture requests are answered without a renderer", "[ui][overlay_frames]") {
  OverlayFrames frames;
  ImTextureData made;
  ImTextureData dropped;
  Request(made, 2, 2, 1);
  Request(dropped, 2, 2, 2);
  HandFrame frame;
  frame.textures.push_back(&made);
  frame.textures.push_back(&dropped);
  frame.Fill(3, 1, &made);
  frames.Publish(frame.data);
  CHECK(made.Status == ImTextureStatus_OK);
  CHECK(made.TexID != ImTextureID_Invalid);

  Request(made, 2, 2, 3);
  dropped.WantDestroyNextFrame = true;
  dropped.SetStatus(ImTextureStatus_WantDestroy);
  frames.Publish(frame.data);
  CHECK(made.Status == ImTextureStatus_OK);
  CHECK(dropped.Status == ImTextureStatus_Destroyed);
  CHECK(dropped.TexID == ImTextureID_Invalid);
}

REX_TEST_CASE("the newest overlay frame is drawn and then drawn again", "[ui][overlay_frames]") {
  OverlayFrames frames;
  HandFrame frame;
  for (ImU32 mark = 1; mark <= 5; ++mark) {
    frame.Fill(static_cast<int>(mark), mark, nullptr);
    frames.Publish(frame.data);
  }
  for (int i = 0; i < 3; ++i) {
    ImDrawData* drawn = frames.Acquire();
    REQUIRE(drawn != nullptr);
    CHECK(drawn->DisplaySize.x == 5.0f);
    CHECK(drawn->CmdLists[0]->VtxBuffer.Size == 5);
  }
  // Fewer lists than before: the old ones do not show.
  frame.data.CmdLists.resize(0);
  frame.data.CmdListsCount = frame.data.TotalVtxCount = frame.data.TotalIdxCount = 0;
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(drawn->TotalVtxCount == 0);
  CHECK(drawn->CmdLists.Size == 0);
}

REX_TEST_CASE("a frame being drawn stays while others are published", "[ui][overlay_frames]") {
  OverlayFrames frames;
  HandFrame frame;
  frame.Fill(4, 1, nullptr);
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  for (ImU32 mark = 2; mark <= 6; ++mark) {
    frame.Fill(40, mark, nullptr);
    frames.Publish(frame.data);
    CHECK(drawn->DisplaySize.x == 1.0f);
    REQUIRE(drawn->CmdLists[0]->VtxBuffer.Size == 4);
    CHECK(drawn->CmdLists[0]->VtxBuffer[3].col == 1);
  }
}

REX_TEST_CASE("a texture request outlives the frames no one drew", "[ui][overlay_frames]") {
  OverlayFrames frames;
  ImTextureData texture;
  Request(texture, 2, 2, 1);
  HandFrame frame;
  frame.textures.push_back(&texture);
  frame.Fill(3, 1, &texture);
  frames.Publish(frame.data);
  Request(texture, 2, 2, 2);
  frames.Publish(frame.data);
  frame.Fill(3, 2, &texture);
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 1);
  ImTextureData& copy = *(*drawn->Textures)[0];
  // Never uploaded, so it is still a create, with the last pixels.
  CHECK(copy.Status == ImTextureStatus_WantCreate);
  CHECK(copy.Pixels[0] == 2);

  // A renderer that could not serve it gets the request again.
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE((*drawn->Textures)[0] == &copy);
  CHECK(copy.Status == ImTextureStatus_WantCreate);
  REQUIRE(copy.Pixels != nullptr);
  CHECK(copy.Pixels[0] == 2);

  Serve(*drawn);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(copy.Status == ImTextureStatus_OK);
  CHECK(copy.TexID == static_cast<ImTextureID>(77));
  CHECK(drawn->CmdLists[0]->CmdBuffer[0].GetTexID() == static_cast<ImTextureID>(77));

  Request(texture, 2, 2, 3);
  frames.Publish(frame.data);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(copy.Status == ImTextureStatus_WantUpdates);
  CHECK(copy.TexID == static_cast<ImTextureID>(77));
  CHECK(copy.Pixels[0] == 3);
}

REX_TEST_CASE("a destroyed texture is served once and then gone", "[ui][overlay_frames]") {
  OverlayFrames frames;
  ImTextureData old_atlas;
  ImTextureData new_atlas;
  Request(old_atlas, 2, 2, 1);
  HandFrame frame;
  frame.textures.push_back(&old_atlas);
  frame.Fill(3, 1, &old_atlas);
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  Serve(*drawn);
  const ImTextureData* old_copy = (*drawn->Textures)[0];

  // The atlas grew: ImGui makes a new texture and destroys the old one. No frame between is drawn.
  Request(new_atlas, 4, 4, 2);
  frame.textures.push_back(&new_atlas);
  frame.Fill(3, 2, &new_atlas);
  frames.Publish(frame.data);
  old_atlas.WantDestroyNextFrame = true;
  old_atlas.SetStatus(ImTextureStatus_WantDestroy);
  frames.Publish(frame.data);
  CHECK(old_copy->Status == ImTextureStatus_OK);

  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 2);
  CHECK((*drawn->Textures)[0] == old_copy);
  CHECK(old_copy->Status == ImTextureStatus_WantDestroy);
  CHECK((*drawn->Textures)[1]->Status == ImTextureStatus_WantCreate);
  CHECK(drawn->CmdLists[0]->CmdBuffer[0].TexRef._TexData == (*drawn->Textures)[1]);
  Serve(*drawn);

  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 1);
  CHECK((*drawn->Textures)[0]->Width == 4);
}

REX_TEST_CASE("a texture its owner dropped is destroyed", "[ui][overlay_frames]") {
  OverlayFrames frames;
  HandFrame frame;
  auto icon = std::make_unique<ImTextureData>();
  Request(*icon, 2, 2, 1);
  frame.textures.push_back(icon.get());
  frame.Fill(3, 1, icon.get());
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  Serve(*drawn);

  // Another icon at the same address is another texture.
  icon->~ImTextureData();
  new (icon.get()) ImTextureData();
  Request(*icon, 8, 8, 2);
  frames.Publish(frame.data);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 2);
  CHECK((*drawn->Textures)[0]->Status == ImTextureStatus_WantDestroy);
  CHECK((*drawn->Textures)[1]->Status == ImTextureStatus_WantCreate);
  CHECK((*drawn->Textures)[1]->Width == 8);
  Serve(*drawn);

  frame.textures.resize(0);
  frame.Fill(3, 2, nullptr);
  icon.reset();
  frames.Publish(frame.data);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 1);
  CHECK((*drawn->Textures)[0]->Status == ImTextureStatus_WantDestroy);
  Serve(*drawn);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(drawn->Textures->Size == 0);
}

REX_TEST_CASE("cleared overlay frames are not drawn and keep their texture requests",
              "[ui][overlay_frames]") {
  OverlayFrames frames;
  ImTextureData texture;
  Request(texture, 2, 2, 5);
  HandFrame frame;
  frame.textures.push_back(&texture);
  frame.Fill(3, 1, &texture);
  frames.Publish(frame.data);
  frames.Clear();
  CHECK(frames.Acquire() == nullptr);
  CHECK(frames.Acquire() == nullptr);

  // A frame on the drawing side goes too.
  frames.Publish(frame.data);
  REQUIRE(frames.Acquire() != nullptr);
  frames.Clear();
  CHECK(frames.Acquire() == nullptr);

  frame.Fill(3, 2, &texture);
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  CHECK(drawn->DisplaySize.x == 2.0f);
  REQUIRE(drawn->Textures->Size == 1);
  CHECK((*drawn->Textures)[0]->Status == ImTextureStatus_WantCreate);
  CHECK((*drawn->Textures)[0]->Pixels[0] == 5);
}

REX_TEST_CASE("a reset leaves nothing of the old ImGui context", "[ui][overlay_frames]") {
  OverlayFrames frames;
  auto texture = std::make_unique<ImTextureData>();
  Request(*texture, 2, 2, 5);
  HandFrame frame;
  frame.textures.push_back(texture.get());
  frame.Fill(3, 1, texture.get());
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  Serve(*drawn);
  frames.Reset();
  texture.reset();
  CHECK(frames.Acquire() == nullptr);

  ImTextureData next;
  Request(next, 4, 4, 6);
  frame.textures.resize(0);
  frame.textures.push_back(&next);
  frame.Fill(3, 2, &next);
  frames.Publish(frame.data);
  drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  REQUIRE(drawn->Textures->Size == 2);
  CHECK((*drawn->Textures)[0]->Status == ImTextureStatus_WantDestroy);
  CHECK((*drawn->Textures)[1]->Status == ImTextureStatus_WantCreate);
}

REX_TEST_CASE("a callback command draws nothing in a copied frame", "[ui][overlay_frames]") {
  OverlayFrames frames;
  HandFrame frame;
  frame.Fill(3, 1, nullptr);
  ImDrawCmd callback;
  callback.ElemCount = 3;
  callback.UserCallback = [](const ImDrawList*, const ImDrawCmd*) {};
  callback.UserCallbackData = &frame;
  frame.list.CmdBuffer.push_back(callback);
  frames.Publish(frame.data);
  ImDrawData* drawn = frames.Acquire();
  REQUIRE(drawn != nullptr);
  const ImDrawList& list = *drawn->CmdLists[0];
  REQUIRE(list.CmdBuffer.Size == 2);
  CHECK(list.CmdBuffer[0].ElemCount == 3);
  CHECK(list.CmdBuffer[1].ElemCount == 0);
  CHECK(list.CmdBuffer[1].UserCallback == nullptr);
  CHECK(list.CmdBuffer[1].UserCallbackData == nullptr);
}

REX_TEST_CASE("overlay frames pass between two threads whole and in order",
              "[ui][overlay_frames]") {
  constexpr ImU32 kFrames = 20000;
  OverlayFrames frames;
  std::atomic<bool> done{false};
  // The publishing thread keeps no reference to a frame, as ImGui reuses its buffers.
  std::thread publisher([&] {
    ImTextureData texture;
    HandFrame frame;
    frame.textures.push_back(&texture);
    for (ImU32 mark = 1; mark <= kFrames; ++mark) {
      if (mark % 7 == 1) {
        Request(texture, 8, 8, static_cast<unsigned char>(mark / 7));
      }
      frame.Fill(static_cast<int>(1 + mark % 61), mark, &texture);
      frames.Publish(frame.data);
      if (mark % 1000 == 0) {
        frames.Clear();
        frames.Publish(frame.data);
      }
    }
    done = true;
  });
  int torn = 0;
  int backwards = 0;
  int bad_textures = 0;
  int drawn_frames = 0;
  float last = 0.0f;
  std::optional<unsigned char> uploaded;
  for (bool finished = false; !finished;) {
    finished = done.load();
    ImDrawData* drawn = frames.Acquire();
    if (!drawn) {
      continue;
    }
    ++drawn_frames;
    const auto mark = static_cast<ImU32>(drawn->DisplaySize.x);
    backwards += drawn->DisplaySize.x < last ? 1 : 0;
    last = drawn->DisplaySize.x;
    const ImDrawList& list = *drawn->CmdLists[0];
    bool whole = drawn->TotalVtxCount == list.VtxBuffer.Size &&
                 list.VtxBuffer.Size == static_cast<int>(1 + mark % 61);
    for (const ImDrawVert& vertex : list.VtxBuffer) {
      whole &= vertex.col == mark;
    }
    torn += whole ? 0 : 1;
    if (drawn->Textures->Size != 1) {
      ++bad_textures;
      continue;
    }
    ImTextureData& texture = *(*drawn->Textures)[0];
    if (texture.Status != ImTextureStatus_OK) {
      const unsigned char value = texture.Pixels[0];
      const bool same = std::all_of(texture.Pixels, texture.Pixels + texture.GetSizeInBytes(),
                                    [value](unsigned char pixel) { return pixel == value; });
      bad_textures += same ? 0 : 1;
      uploaded = value;
      Serve(*drawn);
    }
    // The frame is drawn with the pixels it was built with, though frames between were skipped.
    bad_textures += uploaded == static_cast<unsigned char>((mark - 1) / 7) ? 0 : 1;
    bad_textures += list.CmdBuffer[0].TexRef._TexData == &texture ? 0 : 1;
  }
  publisher.join();
  CHECK(torn == 0);
  CHECK(backwards == 0);
  CHECK(bad_textures == 0);
  CHECK(drawn_frames > 1);
  CHECK(last == static_cast<float>(kFrames));
}

namespace {

using rex::test_ui::g_ui;
using rex::test_ui::UIApp;

/** Draws text while shown, like the FPS line. */
class TextDialog final : public rex::ui::DialogBase {
 public:
  bool Draw(ImGuiIO&) override {
    draw_thread = std::this_thread::get_id();
    ++draws;
    if (shown) {
      ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
      ImGui::Begin("text");
      ImGui::TextUnformatted("60 FPS");
      ImGui::End();
    }
    return true;
  }

  std::atomic<bool> shown{true};
  std::atomic<int> draws{0};
  std::thread::id draw_thread;
};

class RecordingRenderer final : public rex::IOverlayRenderer {
 public:
  void RenderOverlays(ImDrawData& draw_data) override {
    ++frames;
    vertices = draw_data.TotalVtxCount;
    width = draw_data.DisplaySize.x;
    requests = 0;
    for (const ImTextureData* texture : *draw_data.Textures) {
      requests += texture->Status != ImTextureStatus_OK ? 1 : 0;
    }
    Serve(draw_data);
    for (const ImDrawList* list : draw_data.CmdLists) {
      for (const ImDrawCmd& cmd : list->CmdBuffer) {
        untextured += cmd.ElemCount != 0 && cmd.GetTexID() == ImTextureID_Invalid ? 1 : 0;
      }
    }
  }

  std::atomic<int> frames{0};
  int vertices = -1;
  int requests = -1;
  int untextured = 0;
  float width = 0.0f;
};

/** Presents on a thread of its own, on demand. */
class Presenter {
 public:
  explicit Presenter(rex::ui::IUISystem& ui) : ui_(ui) {}

  /** Presents once. Returns whether it ended without the UI thread, which is waiting here. */
  bool Present(std::chrono::milliseconds limit = std::chrono::seconds(5)) {
    std::atomic<bool> finished{false};
    std::thread thread([&] {
      ui_.DrawOverlays(renderer);
      finished = true;
    });
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!finished.load() && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    const bool alone = finished.load();
    while (!finished.load()) {
      pump();
    }
    thread.join();
    return alone;
  }

  std::function<void()> pump;
  RecordingRenderer renderer;

 private:
  rex::ui::IUISystem& ui_;
};

/** Sets the switch for the app started in its scope. */
class AsyncOverlaySwitch {
 public:
  explicit AsyncOverlaySwitch(const char* value) {
    rex::platform::SetEnvironmentValue("DOA4_ASYNC_OVERLAY", value);
  }
  ~AsyncOverlaySwitch() { rex::platform::UnsetEnvironmentValue("DOA4_ASYNC_OVERLAY"); }
};

}  // namespace

REX_TEST_CASE("a present with an overlay open does not wait for the UI thread",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  TextDialog dialog;
  auto guard = app.GetUI().AddDialog(dialog);
  Presenter presenter(app.GetUI());
  presenter.pump = [&] { app.Pump(); };

  // The first present has nothing to show and asks for a frame.
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.frames == 0);
  CHECK(dialog.draws == 0);
  app.Pump();
  CHECK(dialog.draws == 1);
  CHECK(dialog.draw_thread == std::this_thread::get_id());

  // A window without a size is measured first and drawn in the second frame.
  REQUIRE(presenter.Present());
  app.Pump();
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.vertices > 0);
  CHECK(presenter.renderer.untextured == 0);

  // The UI thread is away, as in a drag of the window: the last frame stays on the screen.
  const int draws = dialog.draws;
  const int frames = presenter.renderer.frames;
  for (int i = 0; i < 10; ++i) {
    REQUIRE(presenter.Present());
    CHECK(presenter.renderer.vertices > 0);
    CHECK(presenter.renderer.requests == 0);
  }
  CHECK(dialog.draws == draws);
  CHECK(presenter.renderer.frames == frames + 10);
  // Ten presents asked, one frame is built.
  app.Pump();
  CHECK(dialog.draws == draws + 1);
  app.Pump();
  CHECK(dialog.draws == draws + 1);
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("a present with an overlay open wakes a sleeping UI thread once",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  TextDialog dialog;
  auto guard = app.GetUI().AddDialog(dialog);
  Presenter presenter(app.GetUI());
  presenter.pump = [&] { app.Pump(); };
  app.Pump();
  for (int i = 1; i <= 3; ++i) {
    const int wakes = g_ui.wake_calls;
    REQUIRE(presenter.Present());
    REQUIRE(presenter.Present());
    CHECK(g_ui.wake_calls == wakes + 1);
    app.Pump();
    CHECK(dialog.draws == i);
  }
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("DOA4_ASYNC_OVERLAY=0 builds the overlay during the present",
              "[ui][overlay_frames]") {
  AsyncOverlaySwitch off("0");
  UIApp app;
  REQUIRE(app.Start());
  TextDialog dialog;
  auto guard = app.GetUI().AddDialog(dialog);
  Presenter presenter(app.GetUI());
  presenter.pump = [&] { app.Pump(); };
  CHECK_FALSE(presenter.Present(std::chrono::milliseconds(100)));
  CHECK(presenter.renderer.frames == 1);
  CHECK(dialog.draws == 1);
  CHECK_FALSE(presenter.Present(std::chrono::milliseconds(100)));
  CHECK(presenter.renderer.vertices > 0);
  CHECK(dialog.draws == 2);
  // Nothing was asked for later.
  app.Pump();
  CHECK(dialog.draws == 2);
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("a hidden dialog gives a frame without vertices or texture requests",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  TextDialog dialog;
  auto guard = app.GetUI().AddDialog(dialog);
  Presenter presenter(app.GetUI());
  presenter.pump = [&] { app.Pump(); };
  for (int i = 0; i < 4; ++i) {
    REQUIRE(presenter.Present());
    app.Pump();
  }
  REQUIRE(presenter.renderer.vertices > 0);
  // The frame that still shows it is drawn once more, then the direct present is free to go on.
  dialog.shown = false;
  for (int i = 0; i < 3; ++i) {
    REQUIRE(presenter.Present());
    app.Pump();
  }
  CHECK(presenter.renderer.vertices == 0);
  CHECK(presenter.renderer.requests == 0);
  dialog.shown = true;
  for (int i = 0; i < 3; ++i) {
    REQUIRE(presenter.Present());
    app.Pump();
  }
  CHECK(presenter.renderer.vertices > 0);
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("the frame of a removed dialog does not come back with the next dialog",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  rex::ui::IUISystem& ui = app.GetUI();
  Presenter presenter(ui);
  presenter.pump = [&] { app.Pump(); };
  {
    TextDialog first;
    auto guard = ui.AddDialog(first);
    for (int i = 0; i < 3; ++i) {
      REQUIRE(presenter.Present());
      app.Pump();
    }
    REQUIRE(presenter.renderer.frames > 0);
  }
  const int frames = presenter.renderer.frames;
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.frames == frames);
  app.Pump();
  TextDialog second;
  second.shown = false;
  auto guard = ui.AddDialog(second);
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.frames == frames);
  app.Pump();
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.frames == frames + 1);
  CHECK(presenter.renderer.vertices == 0);
  guard.Reset();
  app.Shutdown();
}

namespace {

/** Closes itself when told to, after it drew once more. */
class SelfClosingDialog final : public rex::ui::DialogBase {
 public:
  bool Draw(ImGuiIO&) override {
    ImGui::GetForegroundDrawList()->AddRectFilled(ImVec2(0, 0), ImVec2(9, 9), IM_COL32_WHITE);
    return !close;
  }
  bool close = false;
};

}  // namespace

REX_TEST_CASE("the last frame of a dialog that closed itself does not come back",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  rex::ui::IUISystem& ui = app.GetUI();
  Presenter presenter(ui);
  presenter.pump = [&] { app.Pump(); };
  SelfClosingDialog first;
  auto first_guard = ui.AddDialog(first);
  REQUIRE(presenter.Present());
  app.Pump();
  REQUIRE(presenter.Present());
  REQUIRE(presenter.renderer.vertices > 0);
  first.close = true;
  app.Pump();
  REQUIRE_FALSE(ui.HasDialogs());
  const int frames = presenter.renderer.frames;
  TextDialog second;
  second.shown = false;
  auto second_guard = ui.AddDialog(second);
  REQUIRE(presenter.Present());
  CHECK(presenter.renderer.frames == frames);
  second_guard.Reset();
  first_guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("an overlay frame follows a resize once the UI thread saw it",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  TextDialog dialog;
  auto guard = app.GetUI().AddDialog(dialog);
  Presenter presenter(app.GetUI());
  presenter.pump = [&] { app.Pump(); };
  for (int i = 0; i < 3; ++i) {
    REQUIRE(presenter.Present());
    app.Pump();
  }
  const float before = presenter.renderer.width;
  REQUIRE(before > 0.0f);
  for (const rex::u32 width : {800u, 1920u, 640u, 333u}) {
    rex::test_ui::DeliverResize(width, 450);
    REQUIRE(presenter.Present());
    app.Pump();
    app.Pump();
    REQUIRE(presenter.Present());
    app.Pump();
    REQUIRE(presenter.Present());
    CHECK(presenter.renderer.width == static_cast<float>(width));
    CHECK(presenter.renderer.vertices > 0);
    CHECK(presenter.renderer.untextured == 0);
  }
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("a font size change reaches the renderer with its texture", "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  rex::ui::IUISystem& ui = app.GetUI();
  TextDialog dialog;
  auto guard = ui.AddDialog(dialog);
  Presenter presenter(ui);
  presenter.pump = [&] { app.Pump(); };
  for (int i = 0; i < 4; ++i) {
    REQUIRE(presenter.Present());
    app.Pump();
  }
  REQUIRE(presenter.Present());
  REQUIRE(presenter.renderer.requests == 0);
  int requests = 0;
  for (const float scale : {3.0f, 7.0f, 1.0f, 12.0f}) {
    ui.GetImGuiStyle().FontScaleMain = scale;
    for (int i = 0; i < 4; ++i) {
      REQUIRE(presenter.Present());
      requests += presenter.renderer.requests;
      app.Pump();
      app.Pump();
    }
    CHECK(presenter.renderer.vertices > 0);
  }
  CHECK(requests > 0);
  CHECK(presenter.renderer.untextured == 0);
  guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("a present thread that never rests leaves the UI thread its other work",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  rex::ui::IUISystem& ui = app.GetUI();
  TextDialog dialog;
  auto guard = ui.AddDialog(dialog);
  std::atomic<bool> running{true};
  RecordingRenderer renderer;
  std::thread worker([&] {
    while (running.load()) {
      ui.DrawOverlays(renderer);
    }
  });
  int posts = 0;
  int turns = 0;
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while ((dialog.draws < 300 || renderer.frames < 300) && std::chrono::steady_clock::now() < end) {
    ui.PostTask([&] { ++posts; });
    dialog.shown = turns % 3 != 0;
    if (turns % 10 == 0) {
      rex::test_ui::DeliverResize(static_cast<rex::u32>(300 + turns % 500), 200);
    }
    app.Pump();
    ++turns;
  }
  CHECK(posts == turns);
  CHECK(renderer.frames >= 300);
  CHECK(dialog.draws >= 300);
  // One frame is built per turn at most, whatever the worker asks for.
  CHECK(dialog.draws <= turns);
  // Shutdown with the worker in the middle of its presents, which no one serves any more.
  guard.Reset();
  app.on_release = [&] {
    running = false;
    worker.join();
  };
  app.Shutdown();
  CHECK_FALSE(worker.joinable());
  CHECK(renderer.untextured == 0);
}

namespace {

/** Holds a present in the renderer until it is released. */
class HeldRenderer final : public rex::IOverlayRenderer {
 public:
  void RenderOverlays(ImDrawData& draw_data) override {
    Serve(draw_data);
    entered = true;
    while (!released.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  std::atomic<bool> entered{false};
  std::atomic<bool> released{false};
};

}  // namespace

REX_TEST_CASE("the UI system stops after the present that is drawing its overlay",
              "[ui][overlay_frames]") {
  UIApp app;
  REQUIRE(app.Start());
  rex::ui::IUISystem& ui = app.GetUI();
  TextDialog dialog;
  auto guard = ui.AddDialog(dialog);
  Presenter presenter(ui);
  presenter.pump = [&] { app.Pump(); };
  REQUIRE(presenter.Present());
  app.Pump();
  HeldRenderer held;
  std::thread worker([&] { ui.DrawOverlays(held); });
  while (!held.entered.load()) {
    std::this_thread::yield();
  }
  guard.Reset();
  std::atomic<bool> stopped{false};
  bool stopped_early = true;
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    stopped_early = stopped.load();
    held.released = true;
  });
  app.Shutdown();
  stopped = true;
  releaser.join();
  worker.join();
  CHECK_FALSE(stopped_early);
}

REX_TEST_CASE("the UI system starts again after a stop with an overlay request open",
              "[ui][overlay_frames]") {
  for (int round = 0; round < 3; ++round) {
    UIApp app;
    REQUIRE(app.Start());
    TextDialog dialog;
    auto guard = app.GetUI().AddDialog(dialog);
    Presenter presenter(app.GetUI());
    presenter.pump = [&] { app.Pump(); };
    REQUIRE(presenter.Present());
    app.Pump();
    REQUIRE(presenter.Present());
    CHECK(presenter.renderer.frames == 1);
    CHECK(presenter.renderer.requests > 0);
    REQUIRE(presenter.Present());
    guard.Reset();
    app.Shutdown();
  }
}

namespace {

class PlainTexture final : public rex::gpu::OverlayTexture {
 public:
  PlainTexture(rex::u32 width, rex::u32 height) : OverlayTexture(width, height) {}
};

class PlainDrawer final : public rex::gpu::IOverlayDrawer {
 public:
  rex::Result<std::unique_ptr<rex::gpu::OverlayTexture>> CreateTexture(
      rex::u32 width, rex::u32 height, rex::gpu::OverlayTextureFilter, bool,
      std::span<const rex::u8> rgba8) override {
    first_byte = rgba8[0];
    return std::unique_ptr<rex::gpu::OverlayTexture>(std::make_unique<PlainTexture>(width, height));
  }
  void Begin(rex::gpu::OverlayDrawContext&, rex::f32, rex::f32) override {}
  void BeginBatch(const rex::gpu::OverlayBatch&) override {}
  void Draw(const rex::gpu::OverlayDraw& draw) override { texture = draw.texture; }
  void EndBatch() override {}
  void End() override {}

  rex::u8 first_byte = 0;
  const rex::gpu::OverlayTexture* texture = nullptr;
};

class PlainContext final : public rex::gpu::OverlayDrawContext {
 public:
  PlainContext() : OverlayDrawContext(nullptr, 640, 480) {}
};

}  // namespace

REX_TEST_CASE("the overlay drawer serves the textures of copied frames", "[ui][overlay_frames]") {
  OverlayFrames frames;
  PlainDrawer drawer;
  PlainContext context;
  rex::gpu::ImGuiOverlay overlay(drawer);
  ImTextureData texture;
  HandFrame frame;
  frame.textures.push_back(&texture);
  const auto draw = [&] {
    frames.Publish(frame.data);
    ImDrawData* drawn = frames.Acquire();
    REQUIRE(drawn != nullptr);
    overlay.UpdateTextures(*drawn);
    overlay.Render(context, *drawn);
  };
  Request(texture, 2, 2, 8);
  frame.Fill(3, 1, &texture);
  draw();
  CHECK(drawer.first_byte == 8);
  const rex::gpu::OverlayTexture* first = drawer.texture;
  REQUIRE(first != nullptr);
  CHECK(overlay.GetTextureCount() == 1);
  draw();
  CHECK(drawer.texture == first);
  Request(texture, 2, 2, 9);
  draw();
  CHECK(drawer.first_byte == 9);
  REQUIRE(drawer.texture != nullptr);
  CHECK(drawer.texture != first);
  CHECK(overlay.GetTextureCount() == 1);
  frame.textures.resize(0);
  frame.Fill(3, 2, nullptr);
  draw();
  CHECK(overlay.GetTextureCount() == 0);
  CHECK(drawer.texture == nullptr);
}
