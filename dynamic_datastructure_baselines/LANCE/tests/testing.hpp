#pragma once

// Minimal test harness. Deliberately dependency-free so the project builds with
// nothing but a CUDA toolkit; swap for a full framework if it ever grows teeth.

#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dygraph::testing {

struct test_case {
  std::string name;
  std::function<void()> body;
};

inline std::vector<test_case>& registry()
{
  static std::vector<test_case> tests;
  return tests;
}

struct registrar {
  registrar(std::string name, std::function<void()> body)
  {
    registry().push_back({std::move(name), std::move(body)});
  }
};

struct assertion_failure : public std::runtime_error {
  explicit assertion_failure(std::string const& what) : std::runtime_error(what) {}
};

[[noreturn]] inline void fail(char const* file, int line, std::string const& msg)
{
  std::ostringstream oss;
  oss << file << ':' << line << ": " << msg;
  throw assertion_failure(oss.str());
}

inline int run_all()
{
  int failures = 0;
  for (auto const& t : registry()) {
    try {
      t.body();
      std::cout << "[  PASS  ] " << t.name << '\n';
    } catch (std::exception const& e) {
      std::cout << "[  FAIL  ] " << t.name << "\n           " << e.what() << '\n';
      ++failures;
    }
  }
  std::cout << "\n" << registry().size() - failures << " passed, " << failures << " failed\n";
  return failures == 0 ? 0 : 1;
}

}  // namespace dygraph::testing

#define DYGRAPH_TEST(name)                                                  \
  static void name();                                                       \
  static ::dygraph::testing::registrar registrar_##name(#name, name);       \
  static void name()

#define CHECK_TRUE(cond)                                                             \
  do {                                                                               \
    if (!(cond)) { ::dygraph::testing::fail(__FILE__, __LINE__, "expected: " #cond); } \
  } while (0)

#define CHECK_EQ(lhs, rhs)                                                    \
  do {                                                                        \
    auto const& _l = (lhs);                                                   \
    auto const& _r = (rhs);                                                   \
    if (!(_l == _r)) {                                                        \
      std::ostringstream _oss;                                                \
      _oss << "expected " #lhs " == " #rhs " (" << _l << " vs " << _r << ")"; \
      ::dygraph::testing::fail(__FILE__, __LINE__, _oss.str());               \
    }                                                                         \
  } while (0)

#define CHECK_THROWS(expr)                                                      \
  do {                                                                          \
    bool _threw = false;                                                        \
    try {                                                                       \
      (void)(expr);                                                             \
    } catch (...) {                                                             \
      _threw = true;                                                            \
    }                                                                           \
    if (!_threw) {                                                              \
      ::dygraph::testing::fail(__FILE__, __LINE__, "expected throw: " #expr);   \
    }                                                                           \
  } while (0)
