// The rule rex_audio_lockstep_set (audio_system.cpp; the rollback exe's rung 2 restore, plan G4-R12, ledger R404)
// writes by: only while the netplay audio lockstep is on, the savestate runtime switch is on (rex::savestate::Enabled,
// design 6.1, G4-F M6 (3)) and no callback is pending (g_audio_done == g_audio_budget now). Pure, so the rollback
// exe's host test (tests/host/rb_rewind_host_test.cpp in the game tree) checks it.
#pragma once

#include <cstdint>

namespace rex::audio {

inline bool LockstepSetAllowed(bool lockstep_on, bool savestate_on, uint64_t done, uint64_t budget) {
  return lockstep_on && savestate_on && done == budget;
}

}  // namespace rex::audio
