#include "storage/TableStatistics.h"
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace inkfuse {

namespace {

constexpr size_t no_row = SIZE_MAX;
/// Foreign keys are followed at most this deep (lineitem -> orders -> customer -> nation -> region is 4).
constexpr size_t max_reference_depth = 8;

uint64_t mix(uint64_t x) {
   x ^= x >> 33;
   x *= 0xff51afd7ed558ccdull;
   x ^= x >> 33;
   x *= 0xc4ceb9fe1a85ec53ull;
   x ^= x >> 33;
   return x;
}

bool isString(BaseColumn& col) {
   return dynamic_cast<IR::String*>(col.getType().get()) != nullptr;
}

/// Reads the rows of a fixed-width column as numbers.
struct NumberReader {
   enum class Kind { Signed,
                     Unsigned,
                     Float };

   explicit NumberReader(BaseColumn& col) : data(col.getRawData()), width(col.getType()->numBytes()) {
      const IR::Type* type = col.getType().get();
      if (dynamic_cast<const IR::Float*>(type)) {
         kind = Kind::Float;
      } else if (dynamic_cast<const IR::UnsignedInt*>(type) || dynamic_cast<const IR::Bool*>(type)) {
         kind = Kind::Unsigned;
      } else if (dynamic_cast<const IR::SignedInt*>(type) || dynamic_cast<const IR::Date*>(type) || dynamic_cast<const IR::Char*>(type)) {
         kind = Kind::Signed;
      } else {
         throw std::runtime_error("statistics: unsupported column type " + type->id());
      }
   }

   /// The raw bytes of the value, zero extended.
   uint64_t bits(size_t row) const {
      uint64_t res = 0;
      std::memcpy(&res, data + row * width, width);
      return res;
   }

   double operator()(size_t row) const {
      const char* value = data + row * width;
      if (kind == Kind::Float) {
         return width == 4 ? static_cast<double>(*reinterpret_cast<const float*>(value)) : *reinterpret_cast<const double*>(value);
      }
      if (kind == Kind::Unsigned) {
         return static_cast<double>(bits(row));
      }
      switch (width) {
         case 1: return *reinterpret_cast<const int8_t*>(value);
         case 2: return *reinterpret_cast<const int16_t*>(value);
         case 4: return *reinterpret_cast<const int32_t*>(value);
         default: return static_cast<double>(*reinterpret_cast<const int64_t*>(value));
      }
   }

   const char* data;
   size_t width;
   Kind kind;
};

/// HyperLogLog with 2^12 registers.
struct HyperLogLog {
   static constexpr size_t index_bits = 12;

   void add(uint64_t hash) {
      const size_t idx = hash >> (64 - index_bits);
      const auto rank = static_cast<uint8_t>(std::countl_zero((hash << index_bits) | (uint64_t{1} << (index_bits - 1))) + 1);
      registers[idx] = std::max(registers[idx], rank);
   }

   double estimate() const {
      const double m = static_cast<double>(registers.size());
      double sum = 0;
      size_t zeros = 0;
      for (const uint8_t reg : registers) {
         sum += std::ldexp(1.0, -static_cast<int>(reg));
         zeros += reg == 0;
      }
      const double raw = 0.7213 / (1.0 + 1.079 / m) * m * m / sum;
      // Few values: linear counting on the empty registers.
      return raw <= 2.5 * m && zeros ? m * std::log(m / static_cast<double>(zeros)) : raw;
   }

   std::array<uint8_t, size_t{1} << index_bits> registers{};
};

double countDistinct(BaseColumn& col) {
   HyperLogLog sketch;
   const size_t rows = col.length();
   if (isString(col)) {
      const char* const* strings = reinterpret_cast<const char* const*>(col.getRawData());
      for (size_t row = 0; row < rows; ++row) {
         sketch.add(mix(std::hash<std::string_view>{}(strings[row])));
      }
   } else {
      const NumberReader reader(col);
      for (size_t row = 0; row < rows; ++row) {
         sketch.add(mix(reader.bits(row)));
      }
   }
   return sketch.estimate();
}

/// `runs` runs of `run_length` consecutive rows, one at a random position of each of `runs` equal parts of the
/// relation. The same data and seed give the same sample.
std::vector<size_t> sampleRows(size_t rows, size_t runs, size_t run_length, uint64_t seed) {
   std::vector<size_t> res;
   if (rows <= runs * run_length) {
      res.resize(rows);
      for (size_t row = 0; row < rows; ++row) {
         res[row] = row;
      }
      return res;
   }
   std::mt19937_64 gen(seed);
   const size_t part = rows / runs;
   res.reserve(runs * run_length);
   for (size_t run = 0; run < runs; ++run) {
      const size_t start = run * part + gen() % (part - run_length + 1);
      for (size_t k = 0; k < run_length; ++k) {
         res.push_back(start + k);
      }
   }
   return res;
}

/// One 64 bit key from one or two integer key values.
uint64_t encodeKey(double first, double second, bool pair) {
   const auto a = static_cast<uint64_t>(static_cast<int64_t>(first));
   if (!pair) {
      return a;
   }
   return (a << 32) | static_cast<uint32_t>(static_cast<int64_t>(second));
}

/// For every key, the first row of `rel` with these values in `key_columns` (no_row if none). One pass over the key
/// columns; a small bitmap skips most rows before the hash lookup.
std::vector<size_t> findRows(StoredRelation& rel, const std::vector<std::string>& key_columns, const std::vector<uint64_t>& keys, const std::vector<char>& valid) {
   constexpr uint64_t filter_bits = uint64_t{1} << 20;
   std::vector<uint64_t> filter(filter_bits / 64, 0);
   std::unordered_map<uint64_t, size_t> row_of_key;
   row_of_key.reserve(keys.size());
   for (size_t k = 0; k < keys.size(); ++k) {
      if (valid[k]) {
         row_of_key.emplace(keys[k], no_row);
         const uint64_t bit = mix(keys[k]) & (filter_bits - 1);
         filter[bit / 64] |= uint64_t{1} << (bit % 64);
      }
   }
   const NumberReader first(rel.getColumn(key_columns[0]));
   const bool pair = key_columns.size() == 2;
   const NumberReader second(rel.getColumn(key_columns[pair ? 1 : 0]));
   const size_t rows = rel.getColumn(key_columns[0]).length();
   for (size_t row = 0; row < rows; ++row) {
      const uint64_t key = encodeKey(first(row), second(row), pair);
      const uint64_t bit = mix(key) & (filter_bits - 1);
      if (!(filter[bit / 64] & (uint64_t{1} << (bit % 64)))) {
         continue;
      }
      auto it = row_of_key.find(key);
      if (it != row_of_key.end() && it->second == no_row) {
         it->second = row;
      }
   }
   std::vector<size_t> res(keys.size(), no_row);
   for (size_t k = 0; k < keys.size(); ++k) {
      if (valid[k]) {
         res[k] = row_of_key.at(keys[k]);
      }
   }
   return res;
}

/// The values of the rows `rows` of `rel`, and of the rows they reference.
std::unique_ptr<RelationSample> buildSample(const Schema& schema, StoredRelation& rel, const std::vector<size_t>& rows, size_t depth) {
   auto sample = std::make_unique<RelationSample>();
   sample->rel = &rel;
   sample->valid.resize(rows.size());
   for (size_t k = 0; k < rows.size(); ++k) {
      sample->valid[k] = rows[k] != no_row;
   }
   sample->columns.resize(rel.columnCount());
   for (size_t c = 0; c < rel.columnCount(); ++c) {
      BaseColumn& col = rel.getColumn(c).second;
      auto& values = sample->columns[c];
      values.numbers.resize(rows.size(), 0.0);
      if (isString(col)) {
         const char* const* strings = reinterpret_cast<const char* const*>(col.getRawData());
         std::unordered_map<std::string_view, size_t> codes;
         for (size_t k = 0; k < rows.size(); ++k) {
            if (sample->valid[k]) {
               const auto [it, added] = codes.emplace(strings[rows[k]], codes.size());
               values.numbers[k] = static_cast<double>(it->second);
            }
         }
         values.dictionary.resize(codes.size());
         for (const auto& [string, code] : codes) {
            values.dictionary[code] = string;
         }
      } else {
         const NumberReader reader(col);
         for (size_t k = 0; k < rows.size(); ++k) {
            if (sample->valid[k]) {
               values.numbers[k] = reader(rows[k]);
            }
         }
      }
   }
   for (const auto& fk : rel.foreign_keys) {
      const bool usable = depth < max_reference_depth && (fk.columns.size() == 1 || fk.columns.size() == 2) && fk.columns.size() == fk.ref_columns.size();
      if (!usable) {
         // Not followed: a cycle, or a key the 64 bit encoding does not cover.
         sample->references.push_back(nullptr);
         continue;
      }
      const bool pair = fk.columns.size() == 2;
      const auto& first = sample->columns[rel.getColumnId(fk.columns[0])].numbers;
      const auto& second = sample->columns[rel.getColumnId(fk.columns[pair ? 1 : 0])].numbers;
      std::vector<uint64_t> keys(rows.size());
      for (size_t k = 0; k < rows.size(); ++k) {
         keys[k] = encodeKey(first[k], second[k], pair);
      }
      StoredRelation& ref = *schema.at(fk.table);
      sample->references.push_back(buildSample(schema, ref, findRows(ref, fk.ref_columns, keys, sample->valid), depth + 1));
   }
   return sample;
}

}

void collectStatistics(Schema& schema, size_t sample_runs, size_t run_length, uint64_t seed) {
   for (auto& entry : schema) {
      StoredRelation* rel = entry.second.get();
      auto stats = std::make_shared<TableStatistics>();
      stats->rows = rel->columnCount() ? rel->getColumn(0).second.length() : 0;
      // Distinct values: one thread per column.
      stats->distinct.assign(rel->columnCount(), 0.0);
      std::vector<std::thread> threads;
      for (size_t c = 0; c < rel->columnCount(); ++c) {
         threads.emplace_back([&, c]() { stats->distinct[c] = countDistinct(rel->getColumn(c).second); });
      }
      for (auto& thread : threads) {
         thread.join();
      }
      const auto rows = sampleRows(stats->rows, sample_runs, run_length, seed);
      stats->run_length = rows.size() == stats->rows ? std::max<size_t>(stats->rows, 1) : run_length;
      stats->sample = std::move(*buildSample(schema, *rel, rows, 0));
      rel->statistics = std::move(stats);
   }
}

}
