/**
 * @file        tests/unit/filesystem/fixed_timestamp_test.cpp
 * @brief       The fixed time every node reports in a lockstep session
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <filesystem>
#include <memory>
#include <string>

#include <rex/filesystem/directory.h>
#include <rex/filesystem/file_stat.h>
#include <rex/filesystem/file_system.h>
#include <rex/filesystem/file_system_factory.h>
#include <rex/filesystem/mount.h>
#include <rex/netplay/lockstep.h>
#include <rex/platform.h>
#include <rex/types.h>

#include "base/module_group.h"
#include "filesystem/node.h"
#include "fixture.h"

#if REX_PLATFORM_WIN32
#include <windows.h>

using rex::filesystem::FileStat;
using rex::filesystem::IFileSystem;
using rex::filesystem::Node;
using rex::filesystem::test::Fixture;
using rex::filesystem::test::TempFolder;
using rex::filesystem::test::WriteHost;

namespace {

constexpr const char* kMountPath = "\\Device\\Test";
/** 2009-01-01, unlike the three host times below. */
constexpr rex::u64 kFixed = 0x01C96BA3E3A74000;
constexpr rex::u64 kCreate = 0x01D5C03669050000;
constexpr rex::u64 kAccess = 0x01D6DFD10C358000;
constexpr rex::u64 kWrite = 0x01D6E09A369F4000;

FILETIME ToFileTime(rex::u64 ticks) {
  return {static_cast<DWORD>(ticks), static_cast<DWORD>(ticks >> 32)};
}

void SetHostTimes(const std::filesystem::path& path) {
  HANDLE file = CreateFileW(path.c_str(), FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  REQUIRE(file != INVALID_HANDLE_VALUE);
  const FILETIME create = ToFileTime(kCreate);
  const FILETIME access = ToFileTime(kAccess);
  const FILETIME write = ToFileTime(kWrite);
  const bool set = SetFileTime(file, &create, &access, &write) != 0;
  CloseHandle(file);
  REQUIRE(set);
}

/** Writes data.bin and sub\more.bin with the three host times. */
void WriteFiles(const std::filesystem::path& folder) {
  WriteHost(folder / "data.bin", "0123456789");
  WriteHost(folder / "sub" / "more.bin", "x");
  SetHostTimes(folder / "data.bin");
  SetHostTimes(folder / "sub" / "more.bin");
}

FileStat StatOf(IFileSystem& files, const std::string& path) {
  auto stat = files.Stat(kMountPath + path);
  REQUIRE(stat);
  return *stat;
}

void CheckTimes(const FileStat& stat, rex::u64 create, rex::u64 access, rex::u64 write) {
  INFO(stat.path);
  CHECK(stat.create_time == create);
  CHECK(stat.access_time == access);
  CHECK(stat.write_time == write);
}

struct FixedTimeOff {
  ~FixedTimeOff() { Node::SetFixedTimestamp(0); }
};

}  // namespace

// Red when a node reports another time with the switch off.
REX_TEST_CASE_METHOD(Fixture, "Nodes report their own times by default",
                     "[filesystem][lockstep]") {
  WriteFiles(GetTemp());
  MountTemp(kMountPath);
  CHECK(Node::GetFixedTimestamp() == 0);
  CheckTimes(StatOf(GetFileSystem(), "\\data.bin"), kCreate, kAccess, kWrite);
  CHECK(StatOf(GetFileSystem(), "\\data.bin").size == 10);
}

// Red when a query, a node kind or a node made before or after the switch keeps its own time.
REX_TEST_CASE_METHOD(Fixture, "Every node reports the fixed timestamp while it is set",
                     "[filesystem][lockstep]") {
  FixedTimeOff off;
  WriteFiles(GetTemp());
  MountTemp(kMountPath);
  Node::SetFixedTimestamp(kFixed);
  CHECK(Node::GetFixedTimestamp() == kFixed);
  for (const char* path : {"\\data.bin", "\\sub", "\\sub\\more.bin"}) {
    CheckTimes(StatOf(GetFileSystem(), path), kFixed, kFixed, kFixed);
  }
  CHECK(StatOf(GetFileSystem(), "\\data.bin").size == 10);

  auto opened = Open(std::string(kMountPath) + "\\data.bin");
  CheckTimes(opened.file->GetInfo(), kFixed, kFixed, kFixed);

  auto list = GetFileSystem().List(kMountPath, "");
  REQUIRE(list);
  int listed = 0;
  while (auto entry = (*list)->Next()) {
    CheckTimes(*entry, kFixed, kFixed, kFixed);
    ++listed;
  }
  CHECK(listed == 2);

  REQUIRE(GetFileSystem().CreateDirectories(std::string(kMountPath) + "\\later"));
  CheckTimes(StatOf(GetFileSystem(), "\\later"), kFixed, kFixed, kFixed);
}

// Red when the switch writes the fixed time into the nodes.
REX_TEST_CASE_METHOD(Fixture, "Nodes report their own times again once the timestamp is cleared",
                     "[filesystem][lockstep]") {
  FixedTimeOff off;
  WriteFiles(GetTemp());
  MountTemp(kMountPath);
  Node::SetFixedTimestamp(kFixed);
  REQUIRE(StatOf(GetFileSystem(), "\\data.bin").write_time == kFixed);
  Node::SetFixedTimestamp(0);
  CheckTimes(StatOf(GetFileSystem(), "\\data.bin"), kCreate, kAccess, kWrite);
}

// Red when the module does not serve IFileTimes or its switch does not reach its file systems.
REX_TEST_CASE("The file system module serves the fixed timestamp",
              "[filesystem][module][lockstep]") {
  TempFolder temp;
  WriteFiles(temp.path);
  rex::ModuleGroup group;
  REQUIRE(group.Load("rexfilesystem").has_value());
  REQUIRE(group.Connect().has_value());
  auto* factory = group.Get<rex::filesystem::IFileSystemFactory>();
  REQUIRE(factory != nullptr);
  auto* times = group.Get<rex::netplay::IFileTimes>();
  REQUIRE(times != nullptr);
  std::unique_ptr<IFileSystem> files = factory->Create();
  REQUIRE(files->Mount({kMountPath, rex::filesystem::ProviderType::kHostDirectory, temp.path,
                        rex::filesystem::MountFlags::kWritable, {}}));

  CHECK(times->GetFixedTimestamp() == 0);
  CheckTimes(StatOf(*files, "\\data.bin"), kCreate, kAccess, kWrite);
  times->SetFixedTimestamp(kFixed);
  CHECK(times->GetFixedTimestamp() == kFixed);
  CheckTimes(StatOf(*files, "\\data.bin"), kFixed, kFixed, kFixed);
  times->SetFixedTimestamp(0);
  CheckTimes(StatOf(*files, "\\data.bin"), kCreate, kAccess, kWrite);
}
#endif
