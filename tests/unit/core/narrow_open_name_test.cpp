/**
 * @file        narrow_open_name_test.cpp
 * @brief       rex::filesystem::NarrowOpenName: a narrow name that opens the same file, or none
 *
 * @license     BSD 3-Clause License
 */

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/filesystem.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

TEST_CASE("NarrowOpenName keeps an ASCII path as it is", "[filesystem][utf8]") {
  const auto path = std::filesystem::temp_directory_path() / "rex_narrow_ascii" / "a.log";
  CHECK(rex::filesystem::NarrowOpenName(path) == path.string());
  std::filesystem::remove_all(path.parent_path());
}

#ifdef _WIN32
TEST_CASE("NarrowOpenName gives a name for the same file, or none", "[filesystem][utf8]") {
  // U+65E5 U+672C: outside every Western code page.
  const auto dir = std::filesystem::temp_directory_path() / L"rex_narrow \x65E5\x672C";
  std::filesystem::remove_all(dir);
  const auto path = dir / "a.log";

  const std::string name = rex::filesystem::NarrowOpenName(path);
  REQUIRE(std::filesystem::is_directory(dir));  // made so a short name can exist

  // The expected result comes from the volume, not from the function under test: a
  // folder with an 8.3 name must give a name; one without (8.3 names off) gives none.
  wchar_t short_folder[MAX_PATH] = {};
  const DWORD n = GetShortPathNameW(dir.c_str(), short_folder, MAX_PATH);
  const bool volume_has_short_name = n > 0 && n < MAX_PATH && dir.native() != short_folder;
  if (GetACP() == CP_UTF8) {
    CHECK(!name.empty());  // every name fits the UTF-8 code page
  } else if (!volume_has_short_name) {
    CHECK(name.empty());
  } else {
    REQUIRE(!name.empty());
    CHECK(name.find('?') == std::string::npos);
    FILE* f = std::fopen(name.c_str(), "wb");  // narrow open, as spdlog does
    REQUIRE(f != nullptr);
    std::fputs("x", f);
    std::fclose(f);
    CHECK(std::filesystem::exists(path));  // the same file, by its real wide name
  }
  std::filesystem::remove_all(dir);
}
#endif
