// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "sd15_tokenizer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include <utf8proc.h>

#include "json.h"

namespace Generators::Diffusion {
namespace {

using HtmlEntities = std::unordered_map<std::string, std::string>;

void AppendCodepoint(std::string& text, utf8proc_int32_t character) {
  utf8proc_uint8_t bytes[4];
  const auto size = utf8proc_encode_char(character, bytes);
  text.append(reinterpret_cast<const char*>(bytes), static_cast<size_t>(size));
}

HtmlEntities LoadHtmlEntities(const fs::path& directory) {
  struct EntitiesElement : JSON::Element {
    Element& OnObject(std::string_view name) override {
      if (name.empty())
        return *this;
      throw JSON::unknown_value_error{};
    }

    void OnValue(std::string_view name, JSON::Value value) override {
      entities.emplace(name, JSON::Get<std::string_view>(value));
    }
    HtmlEntities entities;
  } element;
  const auto path = directory / "html_entities.json";
  if (!fs::exists(path))
    return {};
  auto file = path.open(std::ios::binary);
  if (!file)
    throw std::runtime_error("Could not read tokenizer/html_entities.json.");
  std::ostringstream contents;
  contents << file.rdbuf();
  JSON::Parse(element, contents.str());
  return std::move(element.entities);
}

bool DecodeEntity(std::string_view entity, const HtmlEntities& entities, std::string& result) {
  if (entity.empty())
    return false;
  if (entity.front() != '#') {
    const auto it = entities.find(std::string{entity});
    if (it == entities.end())
      return false;
    result.append(it->second);
    return true;
  }
  entity.remove_prefix(1);
  const bool hexadecimal = !entity.empty() && (entity.front() == 'x' || entity.front() == 'X');
  if (hexadecimal)
    entity.remove_prefix(1);
  uint32_t character{};
  const auto [end, error] = std::from_chars(entity.data(), entity.data() + entity.size(), character,
                                            hexadecimal ? 16 : 10);
  if (error == std::errc::invalid_argument || end != entity.data() + entity.size())
    return false;
  if (error == std::errc::result_out_of_range || character == 0 || character > 0x10ffff ||
      !utf8proc_codepoint_valid(static_cast<int32_t>(character))) {
    character = 0xfffd;
  } else if (character >= 0x80 && character <= 0x9f) {
    // HTML numeric references in this range use legacy Windows-1252 assignments.
    constexpr std::array<uint32_t, 32> replacements{
        0x20ac, 0x81, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021,
        0x02c6, 0x2030, 0x0160, 0x2039, 0x0152, 0x8d, 0x017d, 0x8f,
        0x90, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
        0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0x9d, 0x017e, 0x0178};
    character = replacements[character - 0x80];
  }
  AppendCodepoint(result, static_cast<int32_t>(character));
  return true;
}

std::string DecodeHtml(std::string_view text, const HtmlEntities& entities) {
  std::string decoded;
  decoded.reserve(text.size());
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '&') {
      const auto candidate = text.substr(i + 1, 26);
      const auto end = candidate.find(';');
      if (end != std::string_view::npos && DecodeEntity(candidate.substr(0, end), entities, decoded)) {
        i += end + 1;
        continue;
      }
    }
    decoded.push_back(text[i]);
  }
  return decoded;
}

bool IsWhitespace(utf8proc_int32_t character) {
  const auto category = utf8proc_category(character);
  return (character >= '\t' && character <= '\r') || character == 0x85 ||
         category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}

std::string FoldCharacterWidth(std::string_view text) {
  std::string folded;
  folded.reserve(text.size());
  for (size_t offset = 0; offset < text.size();) {
    utf8proc_int32_t character{};
    const auto* start = text.data() + offset;
    const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(start), text.size() - offset,
                                        &character);
    if (count < 0)
      throw std::invalid_argument("Image prompts must be valid UTF-8.");
    if (character == 0x3000) {
      folded.push_back(' ');
    } else if (character >= 0xff01 && character < 0xfff0) {
      // Apply compatibility decomposition only to halfwidth and fullwidth forms before the common NFC pass.
      constexpr utf8proc_ssize_t capacity = 4;
      constexpr auto flags = static_cast<utf8proc_option_t>(UTF8PROC_COMPAT | UTF8PROC_DECOMPOSE);
      utf8proc_int32_t decomposed[capacity];
      const auto length = utf8proc_decompose_char(character, decomposed, capacity, flags, nullptr);
      if (length < 0 || length > capacity)
        throw std::runtime_error("Could not normalize image prompt character width.");
      for (utf8proc_ssize_t i = 0; i < length; ++i)
        AppendCodepoint(folded, decomposed[i]);
    } else {
      folded.append(start, static_cast<size_t>(count));
    }
    offset += static_cast<size_t>(count);
  }
  return folded;
}

std::string NormalizeClipPrompt(std::string_view text, const HtmlEntities& entities) {
  if (text.empty())
    return {};
  if (text.find('\0') != std::string_view::npos)
    throw std::invalid_argument("Image prompts must not contain embedded nulls.");

  const bool decode_html = !entities.empty() && text.find('<') == std::string_view::npos;
  std::string folded;
  // Width folding can expose an HTML entity, and decoding can introduce a fullwidth character.
  for (int pass = 0; pass < 8; ++pass) {
    auto next = decode_html && text.find('&') != std::string_view::npos
                    ? FoldCharacterWidth(DecodeHtml(text, entities))
                    : FoldCharacterWidth(text);
    const bool done = !decode_html || next == text || next.find('&') == std::string::npos;
    folded = std::move(next);
    if (done)
      break;
    text = folded;
  }
  utf8proc_uint8_t* output{};
  const auto length = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(folded.data()),
                                   static_cast<utf8proc_ssize_t>(folded.size()), &output,
                                   static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(output, std::free);
  if (length < 0)
    throw std::runtime_error(utf8proc_errmsg(length));

  std::string result;
  result.reserve(static_cast<size_t>(length));
  bool pending_space = false;
  for (utf8proc_ssize_t offset = 0; offset < length;) {
    utf8proc_int32_t character{};
    const auto* start = normalized.get() + offset;
    const auto count = utf8proc_iterate(start, length - offset, &character);
    if (count < 0)
      throw std::runtime_error(utf8proc_errmsg(count));
    if (IsWhitespace(character)) {
      pending_space = !result.empty();
    } else {
      if (pending_space)
        result.push_back(' ');
      pending_space = false;
      if (character == 0x02bc || (character >= 0x2018 && character <= 0x201b))
        result.push_back('\'');
      else if (character >= 0x201c && character <= 0x201f)
        result.push_back('"');
      else
        result.append(reinterpret_cast<const char*>(start), static_cast<size_t>(count));
    }
    offset += count;
  }
  return result;
}

}  // namespace

Sd15Tokenizer::Sd15Tokenizer(const fs::path& directory)
    : html_entities_{LoadHtmlEntities(directory)}, tokenizer_{directory, /*add_special_tokens=*/true} {}

std::array<int64_t, 2 * Sd15Tokenizer::kSequenceLength> Sd15Tokenizer::Encode(
    std::string_view negative_prompt, std::string_view prompt) const {
  const auto negative = NormalizeClipPrompt(negative_prompt, html_entities_);
  const auto positive = NormalizeClipPrompt(prompt, html_entities_);
  const char* prompts[]{negative.c_str(), positive.c_str()};
  const auto tokens = tokenizer_.EncodeBatchRows(prompts);
  constexpr int64_t bos = 49406;
  constexpr int64_t eos = 49407;
  std::array<int64_t, 2 * kSequenceLength> ids;
  ids.fill(eos);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto& row = tokens[i];
    if (row.size() < 2 || row.front() != bos || row.back() != eos)
      throw std::runtime_error("Stable Diffusion 1.5 requires CLIP beginning- and end-of-text tokens.");
    std::copy_n(row.begin(), std::min(row.size() - 1, static_cast<size_t>(kSequenceLength - 1)),
                ids.data() + i * kSequenceLength);
  }
  return ids;
}

}  // namespace Generators::Diffusion
