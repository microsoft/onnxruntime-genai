#include "generator/generators.h"
#include "json.h"

#include <cmath>
#include <charconv>
#include <sstream>

namespace JSON {
static constexpr const char* value_names[] = {"string", "number", "bool", "null"};
static_assert(std::size(value_names) == std::variant_size_v<Value>);
static constexpr size_t kMaxNestingDepth = 64;

struct JSON {
  JSON(Element& element, std::string_view document);

 private:
  void Parse_Whitespace();
  void Parse_Object(Element& element, size_t depth);
  void Parse_Array(Element& element, size_t depth);
  void Parse_Value(Element& element, std::string_view name, size_t depth);

  double Parse_Number();
  std::string Parse_String();
  uint32_t Parse_Hex4();
  static void Append_Utf8(std::string& output, uint32_t codepoint);

  bool Skip(char c);  // If *current_ is 'c' skip over it and return true
  template <size_t TCount>
  bool Skip(const char (&sz)[TCount]);  // If current_ matches the given string, skip over it and return true
  unsigned char GetChar();

  const char* begin_;
  const char* current_{begin_};
  const char* end_;
};

void Parse(Element& element, std::string_view document) {
  JSON{element, document};
}

void TranslateException(std::string_view name) {
  try {
    throw;
  } catch (const unknown_value_error&) {
    throw std::runtime_error(" Unknown value \"" + std::string(name) + "\"");
  } catch (const type_mismatch& e) {
    throw std::runtime_error(std::string(name) + " - Expected a " + std::string(value_names[e.expected]) + " but saw a " + std::string(value_names[e.seen]));
  } catch (...) {
    throw;
  }
}

JSON::JSON(Element& element, std::string_view document) : begin_{document.data()}, end_{document.data() + document.size()} {
  try {
    Parse_Value(element, {}, 0);
    element.OnComplete(false);
  } catch (const std::exception& message) {
    // Figure out line number of error by counting carriage returns seen from start to error location
    int line = 1;
    const auto* last_cr = begin_;
    for (const auto* p = begin_; p < current_; p++) {
      if (*p == '\n') {
        line++;
        last_cr = p;
      }
    }

    std::ostringstream oss;
    oss << "JSON Error: " << message.what() << " at line " << line << " index " << static_cast<int>(current_ - last_cr);
    throw std::runtime_error(oss.str());
  }
}

bool JSON::Skip(char c) {
  if (current_ == end_ || *current_ != c) {
    return false;
  }

  current_++;
  return true;
}

template <size_t TCount>
bool JSON::Skip(const char (&sz)[TCount]) {
  size_t const count = TCount - 1;  // Remove the null terminator from the string literal
  if (current_ + count >= end_ || std::strncmp(current_, sz, count) != 0) {
    return false;
  }

  current_ += count;
  return true;
}

unsigned char JSON::GetChar() {
  if (current_ == end_) {
    throw std::runtime_error("Unexpected end of JSON data");
  }

  return *current_++;
}

void JSON::Parse_Whitespace() {
  while (current_ != end_) {
    char const c = *current_;
    if (c == '\x20' || c == '\x9' || c == '\xD' || c == '\xA') {  // Space, tab, cr, lf
      current_++;
      continue;
    }
    if (c == '/' && current_ + 1 < end_) {
      char const next = *(current_ + 1);
      if (next == '/') {
        // Line comment: skip to end of line (or end of data).
        current_ += 2;
        while (current_ != end_ && *current_ != '\n')
          current_++;
        continue;
      }
      if (next == '*') {
        // Block comment: skip to the closing "*/".
        current_ += 2;
        while (current_ != end_ && !(*current_ == '*' && current_ + 1 < end_ && *(current_ + 1) == '/'))
          current_++;
        if (current_ == end_)
          throw std::runtime_error("Unterminated block comment");
        current_ += 2;  // Skip past the closing "*/".
        continue;
      }
    }
    return;
  }
}

void JSON::Parse_Object(Element& element, size_t depth) {
  Parse_Whitespace();
  if (Skip('}')) {
    element.OnComplete(true);
    return;
  }

  while (true) {
    if (!Skip('\"')) {
      throw std::runtime_error("Expecting \" to start next object name, possibly due to an extra trailing ',' before this");
    }

    auto name = Parse_String();

    Parse_Whitespace();
    if (GetChar() != ':') {
      throw std::runtime_error("Expecting :");
    }

    Parse_Value(element, name, depth);

    char const c = GetChar();
    if (c == ',') {
      Parse_Whitespace();
      continue;
    }

    if (c == '}') {
      element.OnComplete(false);
      return;
    }

    throw std::runtime_error("Expecting } or ,");
  }
}

void JSON::Parse_Value(Element& element, std::string_view name, size_t depth) {
  Parse_Whitespace();
  try {
    switch (char const c = GetChar()) {
      case '{': {
        if (depth >= kMaxNestingDepth)
          throw std::runtime_error("Maximum JSON nesting depth exceeded");
        auto& element_object = element.OnObject(name);
        Parse_Object(element_object, depth + 1);
      } break;
      case '[': {
        if (depth >= kMaxNestingDepth)
          throw std::runtime_error("Maximum JSON nesting depth exceeded");
        auto& element_array = element.OnArray(name);
        Parse_Array(element_array, depth + 1);
      } break;
      case '"': {
        element.OnValue(name, Parse_String());
      } break;
      case 't':
        if (Skip("rue")) {
          element.OnValue(name, true);
        }
        break;
      case 'f':
        if (Skip("alse")) {
          element.OnValue(name, false);
        }
        break;
      case 'n':
        if (Skip("ull")) {
          element.OnValue(name, nullptr);
        }
        break;
      default:
        if (c >= '0' && c <= '9' || c == '-') {
          --current_;
          element.OnValue(name, Parse_Number());
        } else
          throw unknown_value_error{};
        break;
    }
  } catch (const std::runtime_error& e) {
    if (!name.empty())
      throw std::runtime_error(std::string(name) + ":" + e.what());
    throw;
  } catch (...) {
    TranslateException(name);
  }

  Parse_Whitespace();
}

void JSON::Parse_Array(Element& element, size_t depth) {
  Parse_Whitespace();
  if (Skip(']')) {
    element.OnComplete(true);
    return;
  }

  while (true) {
    Parse_Value(element, {}, depth);
    char const c = GetChar();
    if (c == ',') {
      continue;
    }
    if (c == ']') {
      element.OnComplete(false);
      return;
    }

    throw std::runtime_error("Expecting ] or ,");
  }
}

double JSON::Parse_Number() {
  double value = NAN;
#if !defined(USE_CXX17) && !defined(__APPLE__)
  auto result = std::from_chars(current_, end_, value);
  if (result.ec != std::errc{}) {
    throw std::runtime_error("Expecting number");
  }
  current_ = result.ptr;
#else
  auto end = const_cast<char*>(end_);
  value = std::strtod(current_, &end);
  if (current_ == end) {
    throw std::runtime_error("Expecting number");
  }
  current_ = end;
#endif
  return value;
}

uint32_t JSON::Parse_Hex4() {
  if (current_ + 4 > end_) {
    throw std::runtime_error("End of file parsing string uXXXX code");
  }
  uint32_t value{};
  auto result = std::from_chars(current_, current_ + 4, value, 16);
  if (result.ec != std::errc{} || result.ptr != current_ + 4) {
    throw std::runtime_error("Error parsing uXXXX code");
  }
  current_ = result.ptr;
  return value;
}

void JSON::Append_Utf8(std::string& output, uint32_t codepoint) {
  if (codepoint <= 0x7f) {
    output.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7ff) {
    output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  } else if (codepoint <= 0xffff) {
    output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  } else {
    output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  }
}

std::string JSON::Parse_String() {
  std::string string;
  while (true) {
    char c = static_cast<char>(GetChar());
    if (c == '"') {
      break;
    }
    if (static_cast<unsigned char>(c) < 0x20) {
      throw std::runtime_error("Unescaped control character in string");
    }

    if (c == '\\') {
      switch (c = GetChar()) {
        case '"':
        case '\\':
        case '/':
          break;
        case 'b':
          c = '\b';
          break;
        case 'n':
          c = '\n';
          break;
        case 'f':
          c = '\f';
          break;
        case 'r':
          c = '\r';
          break;
        case 't':
          c = '\t';
          break;
        case 'u':  // 16-bit unicode escape code
        {
          uint32_t codepoint = Parse_Hex4();
          if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
            if (!Skip('\\') || !Skip('u')) {
              throw std::runtime_error("Invalid JSON surrogate pair");
            }
            const uint32_t low = Parse_Hex4();
            if (low < 0xdc00 || low > 0xdfff) {
              throw std::runtime_error("Invalid JSON surrogate pair");
            }
            codepoint =
                0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
          } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
            throw std::runtime_error("Invalid JSON surrogate pair");
          }
          Append_Utf8(string, codepoint);
          continue;
        }
        default:
          throw std::runtime_error("Invalid JSON escape");
      }
    }
    string.push_back(c);
  }
  return string;
}

}  // namespace JSON
