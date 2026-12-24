/**
 * @file        tests/unit/gpu/direct_present_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <catch2/generators/catch_generators.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <imgui.h>

#include <rex/gpu/graphics_system.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/platform.h>

#include "fake_driver_context.h"
#include "gpu/xenos/host/graphics_provider.h"
#include "gpu/xenos/host/present_policy.h"
#include "gpu/xenos/host/xenos_presentation.h"
#include "gpu/xenos/null/null_xenos_graphics_driver.h"

#if REX_PLATFORM_WIN32
#include <windows.h>
#endif

namespace {

using rex::u32;
using rex::gpu::Presenter;

/** One DriverPaintAndPresent: the thread, whether the overlays were drawn and the guest frame. */
struct PaintRecord {
  std::thread::id thread;
  bool overlays;
  u32 frame;
};

/**
 * Stands in for the swap chain of the real presenter. Like it, it consumes the mailbox in a paint
 * and reports implicit vsync for a vsync connection. overlap is set when two threads were in the
 * swap chain at once, which the real one does not allow.
 */
class FakePresenter final : public Presenter {
 public:
  FakePresenter(const rex::gpu::XenosGraphicsDriverBase& driver, bool guest_thread_paint)
      : Presenter([](bool, bool) {}, driver), guest_thread_paint_(guest_thread_paint) {}

  bool SupportsGuestThreadPaint() const override { return guest_thread_paint_; }
  rex::gpu::Surface::TypeFlags GetSupportedSurfaceTypes() const override {
    return rex::gpu::Surface::kTypeFlagWin32HWND;
  }
  /** Starts the UI tick thread, which paints with overlays wait for. */
  bool Start() { return InitializeCommonSurfaceIndependent(); }

  std::vector<PaintRecord> Take() {
    std::lock_guard lock(mutex_);
    return std::exchange(paints_, {});
  }

  std::atomic<PaintResult> next_result{PaintResult::kPresented};
  std::atomic<int> connects{0};
  /** The vsync value of the newest connection, which the Vulkan swap chain keeps for its life. */
  std::atomic<bool> connected_vsync{false};
  std::atomic<bool> overlap{false};
  /** How long a paint or a connection stays in the swap chain. The real one takes 100 us. */
  std::atomic<int> hold_us{0};
  u32 width = 0;
  using Result = PaintResult;

 protected:
  SurfacePaintConnectResult ConnectOrReconnectPaintingToSurfaceFromUIThread(
      rex::gpu::Surface&, u32 new_width, u32, bool, bool& is_vsync_implicit_out) override {
    Enter();
    ++connects;
    width = new_width;
    connected_vsync = GetPaintConnectionVsync();
    is_vsync_implicit_out = GetPaintConnectionVsync();
    Leave();
    return SurfacePaintConnectResult::kSuccess;
  }
  void DriverDisconnectPaintingFromSurface() override {}
  bool DriverRefreshGuestOutput(
      u32 mailbox_index, u32, u32,
      rex::MoveOnlyFunction<bool(GuestOutputRefreshContext& context)> refresher,
      bool& is_8bpc) override {
    struct Context final : GuestOutputRefreshContext {
      explicit Context(bool& out) : GuestOutputRefreshContext(out) {}
    } context(is_8bpc);
    frames_[mailbox_index] = ++frame_;
    return refresher(context);
  }
  PaintResult DriverPaintAndPresent(bool execute_ui_drawers) override {
    Enter();
    u32 index = 0;
    u32 frame = 0;
    {
      auto lock = ConsumeGuestOutput(index, nullptr, nullptr);
      frame = index == UINT32_MAX ? 0 : frames_[index];
    }
    {
      std::lock_guard lock(mutex_);
      paints_.push_back({std::this_thread::get_id(), execute_ui_drawers, frame});
    }
    Leave();
    return next_result.exchange(PaintResult::kPresented);
  }

 private:
  void Enter() {
    if (inside_.exchange(true)) {
      overlap = true;
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(hold_us);
    while (std::chrono::steady_clock::now() < end) {
      std::this_thread::yield();
    }
  }
  void Leave() { inside_ = false; }

  bool guest_thread_paint_;
  std::atomic<bool> inside_{false};
  std::mutex mutex_;
  std::vector<PaintRecord> paints_;
  u32 frame_ = 0;
  u32 frames_[kGuestOutputMailboxSize] = {};
};

class FakeDrawer final : public rex::gpu::OverlayDrawer {
 public:
  rex::Result<std::unique_ptr<rex::gpu::OverlayTexture>> CreateTexture(
      u32, u32, rex::gpu::OverlayTextureFilter, bool, std::span<const rex::u8>) override {
    return std::unexpected(rex::Error(rex::ErrorCategory::kRuntime, "no textures here"));
  }
  void Begin(rex::gpu::OverlayDrawContext&, rex::f32, rex::f32) override {}
  void BeginBatch(const rex::gpu::OverlayBatch&) override {}
  void Draw(const rex::gpu::OverlayDraw&) override {}
  void EndBatch() override {}
  void End() override {}
};

class FakeProvider final : public rex::gpu::GraphicsProvider {
 public:
  explicit FakeProvider(bool guest_thread_paint) : guest_thread_paint_(guest_thread_paint) {}
  std::unique_ptr<Presenter> CreatePresenter(const rex::gpu::XenosGraphicsDriverBase& driver,
                                             Presenter::HostGPULossCallback) override {
    auto created = std::make_unique<FakePresenter>(driver, guest_thread_paint_);
    presenter = created.get();
    REQUIRE(presenter->Start());
    return created;
  }
  std::unique_ptr<rex::gpu::OverlayDrawer> CreateImmediateDrawer() override {
    return std::make_unique<FakeDrawer>();
  }
  FakePresenter* presenter = nullptr;

 private:
  bool guest_thread_paint_;
};

rex::NativeWindow TestWindow() {
  rex::NativeWindow window;
#if REX_PLATFORM_WIN32
  // The presenter paints only a window that is on a monitor. Nothing here draws to it.
  window.type = rex::NativeWindow::Type::kWin32;
  window.window = GetDesktopWindow();
#endif
  return window;
}

/** The test thread is the present thread, and Swap runs the refresh on another one. */
struct Fixture {
  explicit Fixture(bool guest_thread_paint = true) : provider(guest_thread_paint) {
    rex::gpu::XenosGraphicsDriverBase::SetGraphicsSettings(&settings);
    REQUIRE(driver.Initialize(context));
    presentation = rex::gpu::XenosPresentation::Create(TestWindow(), provider, driver,
                                                       [](bool, bool) {});
    REQUIRE(presentation);
    presentation->Resize(1280, 720);
    REQUIRE(presentation->ConnectToWindow());
    Present();
    presenter().Take();
  }
  ~Fixture() {
    CHECK_FALSE(presenter().overlap.load());
    rex::gpu::unlocked::SetActiveRate(60);
    presentation.reset();
    driver.Shutdown();
    rex::gpu::XenosGraphicsDriverBase::SetGraphicsSettings(nullptr);
  }

  FakePresenter& presenter() { return *provider.presenter; }

  void Swap(bool predicted = false) {
    std::thread([&] {
      guest_thread = std::this_thread::get_id();
      auto refresh = [](Presenter::GuestOutputRefreshContext&) { return true; };
      if (predicted) {
        presenter().RefreshPredictedGuestOutput(1280, 720, 16, 9, refresh);
      } else {
        presenter().RefreshGuestOutput(1280, 720, 16, 9, refresh);
      }
    }).join();
  }
  void Present() { presentation->Present(); }
  void PresentWithOverlay() {
    draw_data.TotalVtxCount = 3;
    presentation->SetOverlays(draw_data);
    presentation->Present();
  }
  /** The frame of a dialog that is registered and shows nothing, like the idle toast. */
  void PresentWithIdleDialog() {
    draw_data.TotalVtxCount = 0;
    presentation->SetOverlays(draw_data);
    presentation->Present();
  }
  /** The paints since the last call must be exactly one, of this kind. */
  void CheckOnePaint(bool on_guest_thread, bool overlays, u32 frame) {
    const auto paints = presenter().Take();
    REQUIRE(paints.size() == 1);
    CHECK((paints[0].thread == guest_thread) == on_guest_thread);
    CHECK((paints[0].thread == std::this_thread::get_id()) == !on_guest_thread);
    CHECK(paints[0].overlays == overlays);
    CHECK(paints[0].frame == frame);
  }

  rex::test::FakeDriverContext context;
  rex::gpu::GraphicsSettings settings;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  FakeProvider provider;
  std::unique_ptr<rex::gpu::XenosPresentation> presentation;
  ImDrawData draw_data;
  std::thread::id guest_thread;
};

}  // namespace

REX_TEST_CASE("direct present needs every condition", "[gpu][direct_present]") {
  using rex::gpu::IsDirectPresent;
  using rex::gpu::PresentRoute;
  constexpr PresentRoute kDirect{};
  STATIC_REQUIRE(IsDirectPresent(kDirect));
  STATIC_REQUIRE_FALSE(IsDirectPresent(PresentRoute{.switched_on = false}));
  STATIC_REQUIRE_FALSE(IsDirectPresent(PresentRoute{.has_overlay = true}));
  STATIC_REQUIRE_FALSE(IsDirectPresent(PresentRoute{.present_vsync = true}));
  STATIC_REQUIRE_FALSE(IsDirectPresent(PresentRoute{.frame_limit = 30.0}));
}

REX_TEST_CASE("a swap told early counts as one frame", "[gpu][direct_present]") {
  rex::test::FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  driver.WaitForFrame(0);

  // The picture is ready: the present thread wakes. The call after the IssueSwap adds nothing.
  driver.NotifySwapEarly();
  CHECK(driver.WaitForFrame(0).new_frame);
  driver.NotifySwap();
  CHECK_FALSE(driver.WaitForFrame(0).new_frame);

  // The next swap, told only after its IssueSwap, counts again.
  driver.NotifySwap();
  CHECK(driver.WaitForFrame(0).new_frame);
  driver.NotifySwap();
  CHECK(driver.WaitForFrame(0).new_frame);
  driver.Shutdown();
}

#if REX_PLATFORM_WIN32

REX_TEST_CASE("without an overlay the guest thread presents each frame once",
              "[gpu][direct_present]") {
  Fixture f;
  for (u32 frame = 1; frame <= 5; ++frame) {
    f.Swap();
    f.Present();
    f.CheckOnePaint(true, false, frame);
  }
  // A wake of the present thread without a new frame paints nothing.
  f.Present();
  CHECK(f.presenter().Take().empty());
}

REX_TEST_CASE("an overlay moves the present to the present thread and back",
              "[gpu][direct_present]") {
  Fixture f;
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 1);

  // The overlay opens on a frame that is on the screen already, so it is drawn again with it.
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 1);
  f.Swap();
  CHECK(f.presenter().Take().empty());
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 2);

  // The overlay closes without a new guest frame. One paint takes it off the screen.
  f.Present();
  f.CheckOnePaint(false, false, 2);
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 3);
}

REX_TEST_CASE("a dialog that shows nothing leaves the present to the guest thread",
              "[gpu][direct_present]") {
  Fixture f;
  for (u32 frame = 1; frame <= 3; ++frame) {
    f.Swap();
    f.PresentWithIdleDialog();
    f.CheckOnePaint(true, false, frame);
  }
  // It starts to show something, and stops.
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 3);
  f.PresentWithIdleDialog();
  f.CheckOnePaint(false, false, 3);
  f.Swap();
  f.PresentWithIdleDialog();
  f.CheckOnePaint(true, false, 4);
  CHECK(f.presenter().GetGuestThreadPresentCount() == 4);
}

REX_TEST_CASE("a texture is uploaded although the frame shows nothing", "[gpu][direct_present]") {
  Fixture f;
  ImTextureData texture;
  texture.Status = ImTextureStatus_WantDestroy;
  texture.WantDestroyNextFrame = true;  // Or ImGui asks for a new one.
  ImVector<ImTextureData*> textures;
  textures.push_back(&texture);
  f.draw_data.Textures = &textures;
  f.PresentWithIdleDialog();
  CHECK(texture.Status == ImTextureStatus_Destroyed);
  f.draw_data.Textures = nullptr;
}

REX_TEST_CASE("with predicted frames every picture is presented before the refresh returns",
              "[gpu][direct_present]") {
  Fixture f;
  const rex::i32 rate = GENERATE(120, 240, 0);
  rex::gpu::unlocked::SetActiveRate(rate);
  rex::gpu::unlocked::SetStoodDown(GENERATE(true, false));
  f.Present();
  CHECK(f.presenter().Take().empty());  // a rate alone changes no route
  u32 frame = 0;
  for (u32 tick = 0; tick < 4; ++tick) {
    // The real one: on the swap chain when the GPU command thread goes on to record the passes.
    f.Swap(false);
    f.CheckOnePaint(true, false, ++frame);
    f.Present();  // the wake of the present thread for it
    for (u32 predicted = 0; predicted < 3; ++predicted) {
      f.Swap(true);
      f.CheckOnePaint(true, false, ++frame);
      f.Present();
    }
    CHECK(f.presenter().Take().empty());  // no picture twice
  }
  CHECK(f.presenter().GetGuestThreadPresentCount() == frame);
}

REX_TEST_CASE("an overlay takes predicted frames to the present thread and back",
              "[gpu][direct_present]") {
  Fixture f;
  rex::gpu::unlocked::SetActiveRate(120);
  f.Present();
  f.Swap(false);
  f.Swap(true);
  REQUIRE(f.presenter().Take().size() == 2);

  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 2);
  f.Swap(false);
  CHECK(f.presenter().Take().empty());
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 3);
  f.Swap(true);
  CHECK(f.presenter().Take().empty());
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 4);
  // The present thread was late: the newest picture only, never the older one after it.
  f.Swap(false);
  f.Swap(true);
  f.PresentWithOverlay();
  f.CheckOnePaint(false, true, 6);

  f.Present();
  f.CheckOnePaint(false, false, 6);
  f.Swap(true);
  f.CheckOnePaint(true, false, 7);
  f.Swap(false);
  f.CheckOnePaint(true, false, 8);
}

REX_TEST_CASE("the display vsync and the frame limit keep the present thread",
              "[gpu][direct_present]") {
  Fixture f;
  const bool vsync = GENERATE(true, false);
  if (vsync) {
    REQUIRE(f.settings.present_vsync.Set(true));
  } else {
    REQUIRE(f.settings.frame_limit.Set(30.0));
  }
  f.Present();
  f.presenter().Take();
  f.Swap();
  CHECK(f.presenter().Take().empty());
  f.Present();
  f.CheckOnePaint(false, true, 1);

  // And back, while running.
  REQUIRE(f.settings.present_vsync.Set(false));
  REQUIRE(f.settings.frame_limit.Set(0.0));
  f.Present();
  f.presenter().Take();
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 2);
}

REX_TEST_CASE("an unlocked rate drops the display vsync and rate 60 takes it back",
              "[gpu][direct_present]") {
  Fixture f;
  const bool overlay = GENERATE(false, true);
  const auto present = [&] { overlay ? f.PresentWithOverlay() : f.Present(); };
  REQUIRE(f.settings.present_vsync.Set(true));
  present();
  CHECK(f.presenter().connected_vsync);
  int connects = f.presenter().connects;
  for (const rex::i32 rate : {120, 60, 0, 60, 240}) {
    // The rate is known only when a title starts, so it changes under an open window.
    rex::gpu::unlocked::SetActiveRate(rate);
    f.Swap();
    present();
    present();
    // One new swap chain for the change, none for the frames after it.
    CHECK(f.presenter().connects == ++connects);
    CHECK(f.presenter().connected_vsync == (rate == 60));
    for (u32 frame = 0; frame < 5; ++frame) {
      f.presenter().Take();
      f.Swap();
      present();
      const auto paints = f.presenter().Take();
      REQUIRE(paints.size() == 1);
      CHECK((paints[0].thread == f.guest_thread) == (rate != 60 && !overlay));
    }
    CHECK(f.presenter().connects == connects);
  }
  // At an unlocked rate the setting changes nothing.
  REQUIRE(f.settings.present_vsync.Set(false));
  f.Swap();
  present();
  CHECK(f.presenter().connects == connects);
}

REX_TEST_CASE("the guest thread leaves a swap chain of the old vsync value to the present thread",
              "[gpu][direct_present]") {
  Fixture f;
  REQUIRE(f.settings.present_vsync.Set(true));
  rex::gpu::unlocked::SetActiveRate(120);
  f.Present();
  f.Swap();
  f.presenter().Take();
  const int connects = f.presenter().connects;

  rex::gpu::unlocked::SetActiveRate(60);
  f.Swap();
  CHECK(f.presenter().Take().empty());
  CHECK(f.presenter().connects == connects);
  f.Present();
  CHECK(f.presenter().connects == connects + 1);
  CHECK(f.presenter().connected_vsync);
  f.CheckOnePaint(false, true, 2);
}

REX_TEST_CASE("a resize and an outdated swap chain reconnect on the present thread",
              "[gpu][direct_present]") {
  Fixture f;
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 1);
  const int connects = f.presenter().connects;

  f.presentation->Resize(1920, 1080);
  CHECK(f.presenter().connects == connects + 1);
  CHECK(f.presenter().width == 1920);
  f.Present();
  f.CheckOnePaint(false, false, 1);
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 2);

  f.presenter().next_result = FakePresenter::Result::kNotPresentedConnectionOutdated;
  const auto direct_before = f.presenter().GetGuestThreadPresentCount();
  f.Swap();
  f.CheckOnePaint(true, false, 3);
  CHECK(f.presenter().GetGuestThreadPresentCount() == direct_before);  // it reached no screen
  CHECK(f.presenter().connects == connects + 1);
  f.Present();
  CHECK(f.presenter().connects == connects + 2);
  f.CheckOnePaint(false, false, 3);
  f.Swap();
  f.Present();
  f.CheckOnePaint(true, false, 4);
}

REX_TEST_CASE("a presenter that has not been proven keeps the present thread",
              "[gpu][direct_present]") {
  Fixture f(false);
  f.Swap();
  CHECK(f.presenter().Take().empty());
  f.Present();
  f.CheckOnePaint(false, true, 1);
}

REX_TEST_CASE("DOA4_DIRECT_PRESENT=0 keeps the present thread", "[gpu][direct_present]") {
  REQUIRE(_putenv_s("DOA4_DIRECT_PRESENT", "0") == 0);
  Fixture f;
  REQUIRE(_putenv_s("DOA4_DIRECT_PRESENT", "") == 0);
  f.Swap();
  CHECK(f.presenter().Take().empty());
  f.Present();
  f.CheckOnePaint(false, true, 1);
}

REX_TEST_CASE("the two threads never share the swap chain while overlays come and go",
              "[gpu][direct_present]") {
  Fixture f;
  // At 120 every second picture is a predicted one.
  const bool predicted = GENERATE(false, true);
  rex::gpu::unlocked::SetActiveRate(predicted ? 120 : 60);
  constexpr u32 kFrames = 3000;
  f.presenter().hold_us = 100;
  std::atomic<bool> done{false};
  std::atomic<u32> made{0};
  std::thread guest([&] {
    for (u32 i = 0; i < kFrames; ++i) {
      auto refresh = [](Presenter::GuestOutputRefreshContext&) { return true; };
      if (predicted && i % 2 == 1) {
        f.presenter().RefreshPredictedGuestOutput(1280, 720, 16, 9, refresh);
      } else {
        f.presenter().RefreshGuestOutput(1280, 720, 16, 9, refresh);
      }
      ++made;
      // Long enough for the present thread to change the route many times.
      const auto next = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
      while (std::chrono::steady_clock::now() < next) {
        std::this_thread::yield();
      }
    }
    done = true;
  });
  const auto guest_id = guest.get_id();
  u32 turns = 0;
  for (; !done; ++turns) {
    if (turns % 16 == 7) {
      f.presentation->Resize(1280 + turns % 5, 720);
    }
    if (turns % 8 < 3) {
      f.PresentWithOverlay();
    } else {
      f.Present();
    }
    // Like the present loop, which waits for the next frame.
    const u32 seen = made;
    while (made == seen && !done) {
      std::this_thread::yield();
    }
    // The next turn starts anywhere in a frame, also while the guest thread is in the swap chain.
    const auto phase = std::chrono::steady_clock::now() + std::chrono::microseconds(turns * 37 % 300);
    while (std::chrono::steady_clock::now() < phase) {
      std::this_thread::yield();
    }
  }
  guest.join();
  f.Present();
  const auto paints = f.presenter().Take();
  u32 direct = 0;
  u32 last = 0;
  bool in_order = true;
  for (const PaintRecord& paint : paints) {
    direct += paint.thread == guest_id;
    in_order &= paint.frame >= last;
    CHECK_FALSE((paint.thread == guest_id && paint.overlays));
    last = paint.frame;
  }
  CHECK(in_order);
  // The newest frame is on the screen at the end, whichever thread put it there.
  CHECK(last == kFrames);
  // Both routes ran, or the test shows nothing.
  CHECK(turns > 8);
  CHECK(direct > 0);
  CHECK(direct < paints.size());
}

#endif  // REX_PLATFORM_WIN32
