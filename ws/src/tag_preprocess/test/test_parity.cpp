// The C++ port against the Python follower law: test/parity_vectors.csv holds inputs and the Python results
// (written by tests/test_cpp_parity.py from follower/follower_law.py).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tag_preprocess/preprocess.hpp"

namespace
{

std::vector<std::string> split(const std::string & s, char sep)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    out.push_back(item);
  }
  if (!s.empty() && s.back() == sep) {
    out.emplace_back();
  }
  return out;
}

double num(const std::string & s)
{
  return std::strtod(s.c_str(), nullptr);
}

std::vector<std::vector<std::string>> rows(const std::string & kind)
{
  std::ifstream in(PARITY_VECTORS);
  EXPECT_TRUE(in.good()) << "cannot open " << PARITY_VECTORS;
  std::vector<std::vector<std::string>> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    auto fields = split(line, ',');
    if (fields[0] == kind) {
      out.push_back(fields);
    }
  }
  return out;
}

}  // namespace

TEST(Parity, TagWidthMatchesPython)
{
  const auto cases = rows("width");
  ASSERT_GE(cases.size(), 100u);
  for (const auto & f : cases) {
    ASSERT_EQ(f.size(), 10u);
    std::array<cv::Point2d, 4> c;
    for (size_t k = 0; k < 4; ++k) {
      c[k] = {num(f[1 + 2 * k]), num(f[2 + 2 * k])};
    }
    const double expected = num(f[9]);
    EXPECT_NEAR(tag_preprocess::tag_width(c), expected, 1e-9 * std::max(1.0, expected));
  }
}

TEST(Parity, TagSelectionMatchesPython)
{
  const auto cases = rows("select");
  ASSERT_GE(cases.size(), 100u);
  for (const auto & f : cases) {
    ASSERT_EQ(f.size(), 6u);
    const auto ids = f[1].empty() ? std::vector<std::string>{} : split(f[1], ';');
    const auto cxs = f[2].empty() ? std::vector<std::string>{} : split(f[2], ';');
    ASSERT_EQ(ids.size(), cxs.size());
    std::vector<tag_preprocess::TagObservation> tags;
    for (size_t i = 0; i < ids.size(); ++i) {
      tag_preprocess::TagObservation t;
      t.id = std::atoi(ids[i].c_str());
      t.center = {num(cxs[i]), 0.0};
      tags.push_back(t);
    }
    const auto target = tag_preprocess::select_target_tag(tags);
    const int expected_id = std::atoi(f[3].c_str());
    if (expected_id < 0) {
      EXPECT_FALSE(target) << "ids " << f[1];
      continue;
    }
    ASSERT_TRUE(target) << "ids " << f[1];
    EXPECT_EQ(target->tag.id, expected_id) << "ids " << f[1];
    EXPECT_DOUBLE_EQ(target->tag.center.x, num(f[4])) << "ids " << f[1];
    EXPECT_DOUBLE_EQ(target->shift_px, num(f[5])) << "ids " << f[1];
  }
}
