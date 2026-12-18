#include "gpu/xenos/host/xenos_presentation.h"

#include <algorithm>
#include <utility>

#include <imgui.h>

#include <rex/gpu/unlocked/scene.h>
#include <rex/logging/log_category.h>

#include "gpu/xenos/env_switch.h"
#include "gpu/xenos/host/immediate_drawer.h"
#include "gpu/xenos/host/present_policy.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"

namespace rex::gpu {

namespace {

/**
 * Reports whether a frame of overlays shows anything or has textures to upload. The achievement
 * toast is a dialog all the time a title runs, so most frames have neither.
 */
bool HasOverlayWork(const ImDrawData& draw_data) {
  if (draw_data.TotalVtxCount != 0) {
    return true;
  }
  return draw_data.Textures != nullptr &&
         std::ranges::any_of(*draw_data.Textures, [](const ImTextureData* texture) {
           return texture->Status != ImTextureStatus_OK &&
                  texture->Status != ImTextureStatus_Destroyed;
         });
}

}  // namespace

XenosPresentation::XenosPresentation(const NativeWindow& window,
                                     const XenosGraphicsDriverBase& driver)
    : driver_(driver),
      direct_present_on_(!EnvEquals("DOA4_DIRECT_PRESENT", "0")),
      surface_(window) {}

std::unique_ptr<XenosPresentation> XenosPresentation::Create(
    const NativeWindow& window, GraphicsProvider& provider, const XenosGraphicsDriverBase& driver,
    Presenter::HostGPULossCallback loss_callback) {
  std::unique_ptr<XenosPresentation> presentation(new XenosPresentation(window, driver));
  presentation->presenter_ = provider.CreatePresenter(driver, std::move(loss_callback));
  if (!presentation->presenter_) {
    return nullptr;
  }
  presentation->drawer_ = provider.CreateImmediateDrawer();
  if (!presentation->drawer_) {
    return nullptr;
  }
  presentation->drawer_->SetPresenter(presentation->presenter_.get());
  presentation->overlay_ = std::make_unique<ImGuiOverlay>(*presentation->drawer_);
  presentation->presenter_->AddOverlayLayer(presentation.get(), 0);
  REXGPU_INFO("direct present: {}",
              presentation->direct_present_on_ &&
                      presentation->presenter_->SupportsGuestThreadPaint()
                  ? "on while nothing needs the present thread"
                  : "off");
  return presentation;
}

XenosPresentation::~XenosPresentation() {
  if (presenter_) {
    REXGPU_INFO("direct present: {} of {} presents, {} route changes",
                presenter_->GetGuestThreadPresentCount(), presenter_->GetHostPresentCount(),
                route_changes_);
    presenter_->RemoveOverlayLayer(this);
    presenter_->Attach(nullptr, nullptr);
  }
  overlay_.reset();
  if (drawer_) {
    drawer_->SetPresenter(nullptr);
  }
  drawer_.reset();
  presenter_.reset();
}

void XenosPresentation::Resize(u32 width, u32 height) {
  surface_.SetSize(width, height);
  if (attached_) {
    presenter_->OnSurfaceResize();
  }
}

bool XenosPresentation::ConnectToWindow() {
  u32 width = 0;
  u32 height = 0;
  if (!surface_.GetSize(width, height)) {
    return false;
  }
  if (!attached_) {
    attached_ = presenter_->Attach(this, &surface_);
  }
  return attached_;
}

void XenosPresentation::SetOverlays(ImDrawData& draw_data) {
  if (!HasOverlayWork(draw_data)) {
    return;
  }
  StopDirectPresent();
  overlay_->UpdateTextures(draw_data);
  draw_data_ = &draw_data;
}

bool XenosPresentation::CanPresentDirectly() const {
  return presenter_->SupportsGuestThreadPaint() &&
         IsDirectPresent({.switched_on = direct_present_on_,
                          .has_overlay = draw_data_ != nullptr,
                          .present_vsync = driver_.IsPresentVSyncEnabled(),
                          .frame_limit = driver_.GetFrameLimit(),
                          .active_rate = unlocked::ActiveRate(),
                          .unlocked_stood_down = unlocked::StoodDown()});
}

void XenosPresentation::StopDirectPresent() {
  if (direct_present_) {
    direct_present_ = false;
    ++route_changes_;
    presenter_->AddOverlayLayer(this, 0);
  }
}

void XenosPresentation::Present() {
  bool force_paint = true;
  if (!CanPresentDirectly()) {
    StopDirectPresent();
  } else if (!direct_present_) {
    // This one paint is forced too, as it takes the last overlay off the screen.
    direct_present_ = true;
    ++route_changes_;
    presenter_->RemoveOverlayLayer(this);
  } else {
    force_paint = false;
  }
  presenter_->Paint(force_paint);
  draw_data_ = nullptr;
}

void XenosPresentation::Draw(OverlayDrawContext& context) {
  if (draw_data_ != nullptr) {
    overlay_->Render(context, *draw_data_);
  }
}

}  // namespace rex::gpu
