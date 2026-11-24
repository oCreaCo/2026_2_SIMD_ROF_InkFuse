#include "codegen/backend_c/SimdLoweringC.h"
#include "codegen/Expression.h"
#include "codegen/IR.h"
#include "codegen/Type.h"
#include <unordered_map>

namespace inkfuse {

const char* simd_lowering_guard = "defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512VBMI2__)";

namespace {

using Opcode = IR::ArithmeticExpr::Opcode;

/// Lane type of a loop variable. Every vector holds 8 lanes.
/// P8: a string, i.e. a `char*`. It can be loaded, copied and stored, but not compared.
enum class Kind { F8, F4, I8, U8, I4, U4, I2, U2, I1, U1, P8, Mask };

std::optional<Kind> kindOf(const IR::Type& type) {
   if (dynamic_cast<const IR::Float*>(&type)) {
      return type.numBytes() == 8 ? Kind::F8 : Kind::F4;
   }
   if (dynamic_cast<const IR::Bool*>(&type)) {
      return Kind::Mask;
   }
   if (dynamic_cast<const IR::String*>(&type)) {
      return Kind::P8;
   }
   if (dynamic_cast<const IR::Date*>(&type)) {
      return Kind::I4;
   }
   if (dynamic_cast<const IR::Char*>(&type)) {
      // `char` is signed on x86.
      return Kind::I1;
   }
   const bool is_signed = dynamic_cast<const IR::SignedInt*>(&type) != nullptr;
   if (!is_signed && !dynamic_cast<const IR::UnsignedInt*>(&type)) {
      return std::nullopt;
   }
   switch (type.numBytes()) {
      case 8: return is_signed ? Kind::I8 : Kind::U8;
      case 4: return is_signed ? Kind::I4 : Kind::U4;
      case 2: return is_signed ? Kind::I2 : Kind::U2;
      case 1: return is_signed ? Kind::I1 : Kind::U1;
      default: return std::nullopt;
   }
}

/// Element width in bytes (8 lanes per vector).
size_t width(Kind k) {
   switch (k) {
      case Kind::F8:
      case Kind::I8:
      case Kind::U8:
      case Kind::P8: return 8;
      case Kind::F4:
      case Kind::I4:
      case Kind::U4: return 4;
      case Kind::I2:
      case Kind::U2: return 2;
      default: return 1;
   }
}

bool isFloat(Kind k) { return k == Kind::F8 || k == Kind::F4; }
bool isUnsigned(Kind k) { return k == Kind::U8 || k == Kind::U4 || k == Kind::U2 || k == Kind::U1; }

std::string vecType(Kind k) {
   switch (k) {
      case Kind::F8: return "__m512d";
      case Kind::F4: return "__m256";
      case Kind::Mask: return "__mmask8";
      default:
         switch (width(k)) {
            case 8: return "__m512i";
            case 4: return "__m256i";
            default: return "__m128i";
         }
   }
}

std::string load(Kind k, const std::string& ptr) {
   switch (k) {
      case Kind::F8: return "_mm512_loadu_pd(" + ptr + ")";
      case Kind::F4: return "_mm256_loadu_ps(" + ptr + ")";
      default:
         switch (width(k)) {
            case 8: return "_mm512_loadu_si512((const void*) (" + ptr + "))";
            case 4: return "_mm256_loadu_si256((const __m256i*) (" + ptr + "))";
            case 2: return "_mm_loadu_si128((const __m128i*) (" + ptr + "))";
            default: return "_mm_loadl_epi64((const __m128i*) (" + ptr + "))";
         }
   }
}

std::string store(Kind k, const std::string& ptr, const std::string& v) {
   switch (k) {
      case Kind::F8: return "_mm512_storeu_pd(" + ptr + ", " + v + ")";
      case Kind::F4: return "_mm256_storeu_ps(" + ptr + ", " + v + ")";
      default:
         switch (width(k)) {
            case 8: return "_mm512_storeu_si512((void*) (" + ptr + "), " + v + ")";
            case 4: return "_mm256_storeu_si256((__m256i*) (" + ptr + "), " + v + ")";
            case 2: return "_mm_storeu_si128((__m128i*) (" + ptr + "), " + v + ")";
            default: return "_mm_storel_epi64((__m128i*) (" + ptr + "), " + v + ")";
         }
   }
}

/// Register compaction: the selected lanes moved to the front, the rest zeroed.
std::string compress(Kind k, const std::string& mask, const std::string& v) {
   switch (k) {
      case Kind::F8: return "_mm512_maskz_compress_pd(" + mask + ", " + v + ")";
      case Kind::F4: return "_mm256_maskz_compress_ps(" + mask + ", " + v + ")";
      default:
         switch (width(k)) {
            case 8: return "_mm512_maskz_compress_epi64(" + mask + ", " + v + ")";
            case 4: return "_mm256_maskz_compress_epi32(" + mask + ", " + v + ")";
            case 2: return "_mm_maskz_compress_epi16(" + mask + ", " + v + ")";
            default: return "_mm_maskz_compress_epi8((__mmask16) " + mask + ", " + v + ")";
         }
   }
}

std::string broadcast(Kind k, const std::string& scalar) {
   switch (k) {
      case Kind::F8: return "_mm512_set1_pd(" + scalar + ")";
      case Kind::F4: return "_mm256_set1_ps(" + scalar + ")";
      default:
         switch (width(k)) {
            case 8: return "_mm512_set1_epi64((long long) (" + scalar + "))";
            case 4: return "_mm256_set1_epi32((int) (" + scalar + "))";
            case 2: return "_mm_set1_epi16((short) (" + scalar + "))";
            default: return "_mm_set1_epi8((char) (" + scalar + "))";
         }
   }
}

std::optional<std::string> compare(Kind k, Opcode op, const std::string& a, const std::string& b) {
   if (k == Kind::P8) {
      return std::nullopt;
   }
   if (isFloat(k)) {
      // Ordered predicates match C semantics for NaN, `!=` is unordered (true for NaN).
      static const std::unordered_map<Opcode, std::string> preds{
         {Opcode::Eq, "_CMP_EQ_OQ"}, {Opcode::Neq, "_CMP_NEQ_UQ"}, {Opcode::Less, "_CMP_LT_OQ"},
         {Opcode::LessEqual, "_CMP_LE_OQ"}, {Opcode::Greater, "_CMP_GT_OQ"}, {Opcode::GreaterEqual, "_CMP_GE_OQ"}};
      if (!preds.count(op)) {
         return std::nullopt;
      }
      const std::string fct = k == Kind::F8 ? "_mm512_cmp_pd_mask" : "_mm256_cmp_ps_mask";
      return fct + "(" + a + ", " + b + ", " + preds.at(op) + ")";
   }
   static const std::unordered_map<Opcode, std::string> preds{
      {Opcode::Eq, "_MM_CMPINT_EQ"}, {Opcode::Neq, "_MM_CMPINT_NE"}, {Opcode::Less, "_MM_CMPINT_LT"},
      {Opcode::LessEqual, "_MM_CMPINT_LE"}, {Opcode::Greater, "_MM_CMPINT_NLE"}, {Opcode::GreaterEqual, "_MM_CMPINT_NLT"}};
   if (!preds.count(op)) {
      return std::nullopt;
   }
   const std::string sign = isUnsigned(k) ? "epu" : "epi";
   std::string fct;
   switch (width(k)) {
      case 8: fct = "_mm512_cmp_" + sign + "64_mask"; break;
      case 4: fct = "_mm256_cmp_" + sign + "32_mask"; break;
      case 2: fct = "_mm_cmp_" + sign + "16_mask"; break;
      default: fct = "_mm_cmp_" + sign + "8_mask"; break;
   }
   // 8- and 16-bit compares of a 128-bit register return a wider mask, only the low 8 lanes are rows.
   return "(__mmask8) " + fct + "(" + a + ", " + b + ", " + preds.at(op) + ")";
}

const IR::DeclareStmt* varRef(const IR::Expr& e) {
   if (auto ref = dynamic_cast<const IR::VarRefExpr*>(&e)) {
      return &ref->declaration;
   }
   return nullptr;
}

bool isConstOne(const IR::Expr& e) {
   auto c = dynamic_cast<const IR::ConstExpr*>(&e);
   return c && c->value->str() == "1";
}

struct Lowering {
   const IR::DeclareStmt* idx = nullptr;
   const IR::DeclareStmt* end = nullptr;
   /// Variables declared inside the loop are vectors (or masks).
   std::unordered_map<const IR::DeclareStmt*, Kind> vec;
   std::vector<std::string> lines;
   std::string failure;

   bool fail(std::string reason) {
      if (failure.empty()) {
         failure = std::move(reason);
      }
      return false;
   }

   /// Loop-invariant scalar: declared outside of the loop, but not the loop index.
   bool isInvariant(const IR::DeclareStmt* decl) const {
      return decl && !vec.count(decl) && decl != idx;
   }

   /// `ptr + idx` with a loop-invariant pointer.
   std::optional<std::string> rowAddress(const IR::Expr& e) const {
      auto add = dynamic_cast<const IR::ArithmeticExpr*>(&e);
      if (!add || add->code != Opcode::Add) {
         return std::nullopt;
      }
      const auto* ptr = varRef(*add->children[0]);
      if (!isInvariant(ptr) || !dynamic_cast<const IR::Pointer*>(ptr->type.get()) || varRef(*add->children[1]) != idx) {
         return std::nullopt;
      }
      return "(" + ptr->name + " + " + idx->name + ")";
   }

   /// Operand of a vector operation of kind `k`: a vector variable of that kind, or a broadcast scalar.
   std::optional<std::string> operand(const IR::Expr& e, Kind k) const {
      if (const auto* decl = varRef(e)) {
         if (vec.count(decl)) {
            if (vec.at(decl) != k) {
               return std::nullopt;
            }
            return decl->name;
         }
         if (isInvariant(decl) && k != Kind::P8) {
            return broadcast(k, decl->name);
         }
         return std::nullopt;
      }
      if (auto c = dynamic_cast<const IR::ConstExpr*>(&e); c && k != Kind::P8) {
         return broadcast(k, c->value->str());
      }
      return std::nullopt;
   }

   /// Translate one statement. `mask` is the filter condition if the statement is inside the filter's if.
   bool statement(const IR::Stmt& stmt, const IR::DeclareStmt* mask, const std::string& indent) {
      if (auto decl = dynamic_cast<const IR::DeclareStmt*>(&stmt)) {
         auto k = kindOf(*decl->type);
         if (!k) {
            return fail("unsupported type of " + decl->name);
         }
         vec[decl] = *k;
         lines.push_back(indent + vecType(*k) + " " + decl->name + ";");
         return true;
      }
      if (auto if_stmt = dynamic_cast<const IR::IfStmt*>(&stmt)) {
         const auto* cond = varRef(*if_stmt->expr);
         if (mask || !cond || !vec.count(cond) || vec.at(cond) != Kind::Mask || !if_stmt->else_block->statements.empty()) {
            return fail("unsupported if");
         }
         lines.push_back(indent + "{");
         lines.push_back(indent + "    // filter on " + cond->name + ": compaction");
         for (const auto& s : if_stmt->if_block->statements) {
            if (!statement(*s, cond, indent + "    ")) {
               return false;
            }
         }
         lines.push_back(indent + "}");
         return true;
      }
      auto assign = dynamic_cast<const IR::AssignmentStmt*>(&stmt);
      if (!assign) {
         return fail("unsupported statement");
      }
      const auto& rhs = *assign->expr;
      if (const auto* target = varRef(*assign->left_side)) {
         if (vec.count(target)) {
            return assignVector(target, rhs, indent);
         }
         // A write to a variable from outside the loop: only counter increments.
         auto add = dynamic_cast<const IR::ArithmeticExpr*>(&rhs);
         if (target == idx || !add || add->code != Opcode::Add || varRef(*add->children[0]) != target || !isConstOne(*add->children[1])) {
            return fail("unsupported write to " + target->name);
         }
         if (!mask) {
            return fail("counter outside the filter");
         }
         lines.push_back(indent + target->name + " = " + target->name + " + __builtin_popcount((unsigned int) " + mask->name + ");");
         return true;
      }
      // Sink store `*(raw + count) = v`.
      auto deref = dynamic_cast<const IR::DerefExpr*>(assign->left_side.get());
      if (!deref) {
         return fail("unsupported assignment target");
      }
      auto add = dynamic_cast<const IR::ArithmeticExpr*>(deref->children[0].get());
      const auto* value = varRef(rhs);
      if (!add || add->code != Opcode::Add || !value || !vec.count(value)) {
         return fail("unsupported store");
      }
      const auto* raw = varRef(*add->children[0]);
      const auto* count = varRef(*add->children[1]);
      if (!isInvariant(raw) || !isInvariant(count)) {
         return fail("unsupported store address");
      }
      const std::string ptr = "(" + raw->name + " + " + count->name + ")";
      const Kind k = vec.at(value);
      if (!mask) {
         return fail("store outside the filter");
      }
      if (k == Kind::Mask) {
         return fail("compaction of a bool");
      }
      lines.push_back(indent + store(k, ptr, compress(k, mask->name, value->name)) + ";");
      return true;
   }

   bool assignVector(const IR::DeclareStmt* target, const IR::Expr& rhs, const std::string& indent) {
      const Kind k = vec.at(target);
      const std::string lhs = indent + target->name + " = ";
      if (auto deref = dynamic_cast<const IR::DerefExpr*>(&rhs)) {
         auto addr = rowAddress(*deref->children[0]);
         if (!addr || k == Kind::Mask) {
            return fail("unsupported load into " + target->name);
         }
         lines.push_back(lhs + load(k, *addr) + ";");
         return true;
      }
      if (const auto* src = varRef(rhs); src && vec.count(src) && vec.at(src) == k) {
         // Copy, e.g. a ColumnFilterLogic redefining an IU.
         lines.push_back(lhs + src->name + ";");
         return true;
      }
      auto arith = dynamic_cast<const IR::ArithmeticExpr*>(&rhs);
      if (!arith || k != Kind::Mask) {
         return fail("unsupported expression for " + target->name);
      }
      const auto& l = *arith->children[0];
      const auto& r = *arith->children[1];
      if (arith->code == Opcode::And || arith->code == Opcode::Or) {
         auto a = operand(l, Kind::Mask);
         auto b = operand(r, Kind::Mask);
         if (!a || !b || !vec.count(varRef(l)) || !vec.count(varRef(r))) {
            return fail("unsupported logic for " + target->name);
         }
         lines.push_back(lhs + "(__mmask8) (" + *a + (arith->code == Opcode::And ? " & " : " | ") + *b + ");");
         return true;
      }
      // Comparison: the lane type comes from the vector operand.
      std::optional<Kind> operand_kind;
      for (const IR::Expr* e : {&l, &r}) {
         if (const auto* decl = varRef(*e); decl && vec.count(decl)) {
            operand_kind = vec.at(decl);
            break;
         }
      }
      if (!operand_kind || *operand_kind == Kind::Mask) {
         return fail("unsupported comparison for " + target->name);
      }
      auto a = operand(l, *operand_kind);
      auto b = operand(r, *operand_kind);
      std::optional<std::string> cmp;
      if (a && b) {
         cmp = compare(*operand_kind, arith->code, *a, *b);
      }
      if (!cmp) {
         return fail("unsupported comparison for " + target->name);
      }
      lines.push_back(lhs + *cmp + ";");
      return true;
   }
};

}

std::optional<std::vector<std::string>> lowerSimdWhile(const IR::WhileStmt& loop, std::string* failure_reason) {
   Lowering low;
   auto cond = dynamic_cast<const IR::ArithmeticExpr*>(loop.expr.get());
   if (cond && cond->code == Opcode::Less) {
      low.idx = varRef(*cond->children[0]);
      low.end = varRef(*cond->children[1]);
   }
   const auto& body = loop.while_block->statements;
   bool ok = low.idx && low.end && !body.empty();
   if (!ok) {
      low.fail("unsupported loop condition");
   }
   if (ok) {
      // The last statement has to be `idx = idx + 1`.
      auto inc = dynamic_cast<const IR::AssignmentStmt*>(body.back().get());
      auto add = inc ? dynamic_cast<const IR::ArithmeticExpr*>(inc->expr.get()) : nullptr;
      ok = inc && varRef(*inc->left_side) == low.idx && add && add->code == Opcode::Add &&
         varRef(*add->children[0]) == low.idx && isConstOne(*add->children[1]);
      if (!ok) {
         low.fail("loop does not end with idx = idx + 1");
      }
   }
   if (ok) {
      low.lines.push_back("// Step 2b: explicit AVX-512 loop, 8 rows per iteration. The scalar loop below handles the rest.");
      low.lines.push_back("while (" + low.idx->name + " + 8 <= " + low.end->name + ")");
      low.lines.push_back("{");
      for (size_t k = 0; ok && k + 1 < body.size(); ++k) {
         ok = low.statement(*body[k], nullptr, "    ");
      }
      low.lines.push_back("    " + low.idx->name + " = " + low.idx->name + " + 8;");
      low.lines.push_back("}");
   }
   if (!ok) {
      if (failure_reason) {
         *failure_reason = low.failure;
      }
      return std::nullopt;
   }
   return std::move(low.lines);
}

}
