#include "codegen/backend_c/SimdLoweringC.h"
#include "codegen/Expression.h"
#include "codegen/IR.h"
#include "codegen/Type.h"
#include <functional>
#include <unordered_map>
#include <unordered_set>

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

   /// SIMD aggregation mode (lowerSimdAggWhile). Unset for the predicate fragment lowering.
   struct Agg {
      /// Groups kept in registers (dictionary size K).
      size_t groups = 0;
      std::function<std::string(const IR::Expr&)> expr_c;
      /// Pointers declared in the loop (lookup result, state pointers): neither vectors nor loop-invariant.
      std::unordered_set<const IR::DeclareStmt*> ptrs;
      /// Scratch pad the key is packed into: `*(T*) (scratch + offset) = value`.
      const IR::DeclareStmt* scratch = nullptr;
      struct KeyPart {
         const IR::DeclareStmt* value;
         std::string offset;
         size_t width;
      };
      std::vector<KeyPart> key;
      /// `lookup = ht_sk_lookup_or_insert(obj, scratch)`.
      const IR::DeclareStmt* lookup = nullptr;
      const IR::DeclareStmt* lookup_mask = nullptr;
      std::string fct;
      std::string obj;
      /// State pointer `lookup + offset` -> offset variable.
      std::unordered_map<const IR::DeclareStmt*, std::string> states;
      /// `*(T*) state = v + *(T*) state` with a vector v: one register accumulator per group.
      struct Sum {
         std::string offset;
         Kind kind;
      };
      std::vector<Sum> sums;
      /// `*(T*) state = c + *(T*) state` with a constant c: c times the group's row count.
      struct Count {
         std::string offset;
         std::string ctype;
         std::string step;
      };
      std::vector<Count> counts;
   };
   std::optional<Agg> agg;

   bool fail(std::string reason) {
      if (failure.empty()) {
         failure = std::move(reason);
      }
      return false;
   }

   /// Loop-invariant scalar: declared outside of the loop, but not the loop index.
   bool isInvariant(const IR::DeclareStmt* decl) const {
      return decl && !vec.count(decl) && decl != idx && !(agg && agg->ptrs.count(decl));
   }

   /// Every variable referenced by the expression is loop-invariant.
   bool invariantExpr(const IR::Expr& e) const {
      if (const auto* decl = varRef(e); decl && !isInvariant(decl)) {
         return false;
      }
      for (const auto& child : e.children) {
         if (!invariantExpr(*child)) {
            return false;
         }
      }
      return true;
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
         if (agg && dynamic_cast<const IR::Pointer*>(decl->type.get())) {
            agg->ptrs.insert(decl);
            return true;
         }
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
         if (agg) {
            return agg->ptrs.count(target) ? aggPointer(target, rhs, mask, indent) : fail("unsupported write to " + target->name);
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
      if (agg) {
         return aggStore(*deref, rhs, mask, indent);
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
      if (arith && agg && k != Kind::Mask) {
         return aggArithmetic(lhs, *arith, k);
      }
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

   std::string passMask(const IR::DeclareStmt* mask) const {
      return mask ? mask->name : "(__mmask8) 0xFF";
   }

   /// Aggregation mode: `+ - * /` on doubles, `+ -` on 64-bit integers.
   bool aggArithmetic(const std::string& lhs, const IR::ArithmeticExpr& arith, Kind k) {
      static const std::unordered_map<Opcode, std::string> f8{
         {Opcode::Add, "_mm512_add_pd"}, {Opcode::Subtract, "_mm512_sub_pd"}, {Opcode::Multiply, "_mm512_mul_pd"}, {Opcode::Divide, "_mm512_div_pd"}};
      static const std::unordered_map<Opcode, std::string> i8{{Opcode::Add, "_mm512_add_epi64"}, {Opcode::Subtract, "_mm512_sub_epi64"}};
      const auto& ops = k == Kind::F8 ? f8 : i8;
      if ((k != Kind::F8 && k != Kind::I8 && k != Kind::U8) || !ops.count(arith.code)) {
         return fail("unsupported arithmetic");
      }
      auto a = operand(*arith.children[0], k);
      auto b = operand(*arith.children[1], k);
      if (!a || !b) {
         return fail("unsupported arithmetic operand");
      }
      lines.push_back(lhs + ops.at(arith.code) + "(" + *a + ", " + *b + ");");
      return true;
   }

   /// Aggregation mode: the hash table lookup, or a state pointer `lookup + offset`.
   bool aggPointer(const IR::DeclareStmt* target, const IR::Expr& rhs, const IR::DeclareStmt* mask, const std::string& indent) {
      if (auto call = dynamic_cast<const IR::InvokeFctExpr*>(&rhs)) {
         if (call->fct.name != "ht_sk_lookup_or_insert" || agg->lookup || call->children.size() != 2 || !agg->scratch ||
             varRef(*call->children[1]) != agg->scratch || !invariantExpr(*call->children[0]) || agg->key.empty()) {
            return fail("unsupported call");
         }
         agg->lookup = target;
         agg->lookup_mask = mask;
         agg->fct = call->fct.name;
         agg->obj = agg->expr_c(*call->children[0]);
         // The packed key as a 64-bit integer per lane: the key bytes at their scratch pad offsets.
         lines.push_back(indent + "simd_agg_key = _mm512_setzero_si512();");
         for (const auto& part : agg->key) {
            const Kind k = vec.at(part.value);
            std::string wide;
            switch (width(k)) {
               case 1: wide = "_mm512_cvtepu8_epi64(" + part.value->name + ")"; break;
               case 2: wide = "_mm512_cvtepu16_epi64(" + part.value->name + ")"; break;
               case 4: wide = "_mm512_cvtepu32_epi64(" + part.value->name + ")"; break;
               default: wide = part.value->name; break;
            }
            lines.push_back(indent + "simd_agg_key = _mm512_or_si512(simd_agg_key, _mm512_sllv_epi64(" + wide + ", _mm512_set1_epi64(8 * (long long) " + part.offset + ")));");
         }
         // One mask per known group, the remaining passing rows take the scalar path.
         std::string any;
         for (size_t g = 0; g < agg->groups; ++g) {
            const std::string m = "simd_agg_m" + std::to_string(g);
            lines.push_back(indent + m + " = _mm512_mask_cmpeq_epi64_mask((__mmask8) (" + passMask(mask) + " & simd_agg_live[" + std::to_string(g) +
                            "]), simd_agg_key, _mm512_set1_epi64((long long) simd_agg_dict[" + std::to_string(g) + "]));");
            any += (g ? " | " : "") + m;
         }
         lines.push_back(indent + "simd_agg_miss = (__mmask8) (" + passMask(mask) + " & ~(" + any + "));");
         // A batch with rows of unknown groups leaves the hot loop before it updates any register. The hot loop
         // then has no calls, and the accumulators stay in registers (a call clobbers all vector registers).
         lines.push_back(indent + "if (simd_agg_miss) break;");
         return true;
      }
      auto add = dynamic_cast<const IR::ArithmeticExpr*>(&rhs);
      if (!add || add->code != Opcode::Add || !agg->lookup || varRef(*add->children[0]) != agg->lookup) {
         return fail("unsupported pointer " + target->name);
      }
      const auto* offset = varRef(*add->children[1]);
      if (!isInvariant(offset)) {
         return fail("unsupported state offset");
      }
      agg->states[target] = offset->name;
      return true;
   }

   /// Aggregation mode: a key store into the scratch pad, or an aggregate state update.
   bool aggStore(const IR::DerefExpr& deref, const IR::Expr& rhs, const IR::DeclareStmt* mask, const std::string& indent) {
      auto cast = dynamic_cast<const IR::CastExpr*>(deref.children[0].get());
      const auto* ptr_type = cast ? dynamic_cast<const IR::Pointer*>(cast->type.get()) : nullptr;
      if (!ptr_type) {
         return fail("unsupported store");
      }
      const auto target_kind = kindOf(*ptr_type->pointed_to);
      // Key store `*(T*) (scratch + offset) = v`, before the lookup.
      if (auto add = dynamic_cast<const IR::ArithmeticExpr*>(cast->children[0].get())) {
         const auto* scratch = varRef(*add->children[0]);
         const auto* offset = varRef(*add->children[1]);
         const auto* value = varRef(rhs);
         if (add->code != Opcode::Add || agg->lookup || !isInvariant(scratch) || !isInvariant(offset) || !value || !vec.count(value) ||
             (agg->scratch && agg->scratch != scratch) || (!agg->key.empty() && agg->lookup_mask != mask)) {
            return fail("unsupported key store");
         }
         const Kind k = vec.at(value);
         if (k == Kind::Mask || k == Kind::P8 || isFloat(k) || target_kind != k) {
            return fail("unsupported key type");
         }
         size_t key_width = width(k);
         for (const auto& part : agg->key) {
            key_width += part.width;
         }
         if (key_width > 8) {
            return fail("key wider than 8 bytes");
         }
         agg->scratch = scratch;
         agg->lookup_mask = mask;
         agg->key.push_back({value, offset->name, width(k)});
         return true;
      }
      // State update `*(T*) state = v + *(T*) state`, after the lookup.
      const auto* state = varRef(*cast->children[0]);
      auto sum = dynamic_cast<const IR::ArithmeticExpr*>(&rhs);
      if (!state || !agg->states.count(state) || mask != agg->lookup_mask || !sum || sum->code != Opcode::Add || !target_kind) {
         return fail("unsupported state update");
      }
      auto old = dynamic_cast<const IR::DerefExpr*>(sum->children[1].get());
      auto old_cast = old ? dynamic_cast<const IR::CastExpr*>(old->children[0].get()) : nullptr;
      if (!old_cast || varRef(*old_cast->children[0]) != state || old_cast->type->id() != cast->type->id()) {
         return fail("unsupported state update");
      }
      const Kind k = *target_kind;
      const std::string& offset = agg->states.at(state);
      if (const auto* value = varRef(*sum->children[0]); value && vec.count(value) && vec.at(value) == k &&
          (k == Kind::F8 || k == Kind::I8 || k == Kind::U8)) {
         const size_t s = agg->sums.size();
         agg->sums.push_back({offset, k});
         for (size_t g = 0; g < agg->groups; ++g) {
            const std::string acc = "simd_agg_acc" + std::to_string(s) + "_" + std::to_string(g);
            const std::string m = "simd_agg_m" + std::to_string(g);
            const std::string fct = k == Kind::F8 ? "_mm512_mask_add_pd" : "_mm512_mask_add_epi64";
            lines.push_back(indent + acc + " = " + fct + "(" + acc + ", " + m + ", " + acc + ", " + value->name + ");");
         }
         return true;
      }
      auto c = dynamic_cast<const IR::ConstExpr*>(sum->children[0].get());
      if (c && (k == Kind::I8 || k == Kind::U8)) {
         agg->counts.push_back({offset, k == Kind::I8 ? "int64_t" : "uint64_t", c->value->str()});
         return true;
      }
      return fail("unsupported state update");
   }
};

}

namespace {

/// Loop shape `while (idx < end) { ... idx = idx + 1; }`, sets `low.idx` and `low.end`.
bool loopShape(Lowering& low, const IR::WhileStmt& loop) {
   auto cond = dynamic_cast<const IR::ArithmeticExpr*>(loop.expr.get());
   if (cond && cond->code == Opcode::Less) {
      low.idx = varRef(*cond->children[0]);
      low.end = varRef(*cond->children[1]);
   }
   const auto& body = loop.while_block->statements;
   if (!low.idx || !low.end || body.empty()) {
      return low.fail("unsupported loop condition");
   }
   auto inc = dynamic_cast<const IR::AssignmentStmt*>(body.back().get());
   auto add = inc ? dynamic_cast<const IR::ArithmeticExpr*>(inc->expr.get()) : nullptr;
   if (!(inc && varRef(*inc->left_side) == low.idx && add && add->code == Opcode::Add && varRef(*add->children[0]) == low.idx && isConstOne(*add->children[1]))) {
      return low.fail("loop does not end with idx = idx + 1");
   }
   return true;
}

}

std::optional<std::vector<std::string>> lowerSimdAggWhile(const IR::WhileStmt& loop, size_t max_groups, const std::function<std::string(const IR::Expr&)>& expr_c,
                                                          const std::vector<std::string>& scalar_row_body, std::string* failure_reason) {
   Lowering low;
   low.agg.emplace();
   auto& agg = *low.agg;
   agg.groups = max_groups;
   agg.expr_c = expr_c;
   std::vector<std::string> body_lines;
   bool ok = loopShape(low, loop);
   if (ok && (max_groups == 0 || max_groups > 8)) {
      ok = low.fail("unsupported group count");
   }
   const auto& body = loop.while_block->statements;
   for (size_t k = 0; ok && k + 1 < body.size(); ++k) {
      ok = low.statement(*body[k], nullptr, "    ");
   }
   if (ok && (!agg.lookup || (agg.sums.empty() && agg.counts.empty()))) {
      ok = low.fail("no simple-key hash aggregation");
   }
   // Register budget: the accumulators of all groups, plus room for the inputs and the masks.
   if (ok && agg.groups * agg.sums.size() > 24) {
      ok = low.fail("too many accumulators");
   }
   if (!ok) {
      if (failure_reason) {
         *failure_reason = low.failure;
      }
      return std::nullopt;
   }
   const std::string K = std::to_string(agg.groups);
   const std::string& idx = low.idx->name;
   auto groupVar = [](const std::string& prefix, size_t g) { return prefix + std::to_string(g); };
   auto accVar = [](size_t s, size_t g) { return "simd_agg_acc" + std::to_string(s) + "_" + std::to_string(g); };
   std::vector<std::string> out;
   out.push_back("// SIMD aggregation (Phase 9): 8 rows per iteration, up to " + K + " groups in registers. Rows of other groups");
   out.push_back("// take the scalar path, the registers are added to the hash table after the loop. The scalar loop below handles the rest.");
   // The dictionary is a per-thread cache of keys seen in earlier morsels: only the first morsel of a thread pays
   // the scalar path for its new keys. A group without rows in this morsel is not flushed.
   out.push_back("static __thread uint64_t simd_agg_tdict[" + K + "];");
   out.push_back("static __thread int simd_agg_tn;");
   out.push_back("uint64_t simd_agg_dict[" + K + "];");
   out.push_back("__mmask8 simd_agg_live[" + K + "];");
   out.push_back("int simd_agg_n = simd_agg_tn;");
   out.push_back("for (int g = 0; g < " + K + "; ++g) { simd_agg_dict[g] = simd_agg_tdict[g]; simd_agg_live[g] = (__mmask8) (g < simd_agg_n ? 0xFF : 0); }");
   for (size_t g = 0; g < agg.groups; ++g) {
      for (size_t s = 0; s < agg.sums.size(); ++s) {
         const bool f = agg.sums[s].kind == Kind::F8;
         out.push_back(std::string(f ? "__m512d " : "__m512i ") + accVar(s, g) + " = " + (f ? "_mm512_setzero_pd()" : "_mm512_setzero_si512()") + ";");
      }
      out.push_back("int64_t " + groupVar("simd_agg_cnt", g) + " = 0;");
   }
   // The lane key holds the packed key only if every key part lies in its first 8 bytes.
   std::string fits = "1";
   for (const auto& part : agg.key) {
      fits += " && " + part.offset + " + " + std::to_string(part.width) + " <= 8";
   }
   out.push_back("const int simd_agg_ok = " + fits + ";");
   out.push_back("__m512i simd_agg_key = _mm512_setzero_si512();");
   out.push_back("__mmask8 simd_agg_miss = 0;");
   out.push_back("while (simd_agg_ok && " + idx + " + 8 <= " + low.end->name + ")");
   out.push_back("{");
   out.push_back("    while (" + idx + " + 8 <= " + low.end->name + ")");
   out.push_back("    {");
   out.push_back("        simd_agg_miss = 0;");
   for (size_t g = 0; g < agg.groups; ++g) {
      out.push_back("        __mmask8 " + groupVar("simd_agg_m", g) + " = 0;");
   }
   for (const auto& line : low.lines) {
      out.push_back("    " + line);
   }
   for (size_t g = 0; g < agg.groups; ++g) {
      out.push_back("        " + groupVar("simd_agg_cnt", g) + " += __builtin_popcount((unsigned int) " + groupVar("simd_agg_m", g) + ");");
   }
   out.push_back("        " + idx + " = " + idx + " + 8;");
   out.push_back("    }");
   out.push_back("    if (" + idx + " + 8 > " + low.end->name + ")");
   out.push_back("    {");
   out.push_back("        break;");
   out.push_back("    }");
   // The batch at idx has rows of unknown groups: they join the dictionary if there is room, and the
   // whole batch runs the original scalar code (its rows are not in the registers).
   out.push_back("    uint64_t simd_agg_lanes[8];");
   out.push_back("    _mm512_storeu_si512((void*) simd_agg_lanes, simd_agg_key);");
   out.push_back("    do");
   out.push_back("    {");
   out.push_back("        const uint64_t simd_agg_k = simd_agg_lanes[__builtin_ctz((unsigned int) simd_agg_miss)];");
   out.push_back("        simd_agg_miss = (__mmask8) (simd_agg_miss & (simd_agg_miss - 1));");
   out.push_back("        int simd_agg_known = 0;");
   out.push_back("        for (int g = 0; g < simd_agg_n; ++g) simd_agg_known |= simd_agg_dict[g] == simd_agg_k;");
   out.push_back("        if (!simd_agg_known && simd_agg_n < " + K + ") { simd_agg_dict[simd_agg_n] = simd_agg_k; simd_agg_live[simd_agg_n] = (__mmask8) 0xFF; simd_agg_n++; }");
   out.push_back("    } while (simd_agg_miss);");
   out.push_back("    const uint64_t simd_agg_batch_end = " + idx + " + 8;");
   out.push_back("    while (" + idx + " < simd_agg_batch_end)");
   out.push_back("    {");
   for (const auto& line : scalar_row_body) {
      out.push_back("        " + line);
   }
   out.push_back("        " + idx + " = " + idx + " + 1;");
   out.push_back("    }");
   out.push_back("}");
   // Flush the registers of each known group into its hash table entry.
   for (size_t g = 0; g < agg.groups; ++g) {
      out.push_back("if (simd_agg_n > " + std::to_string(g) + " && " + groupVar("simd_agg_cnt", g) + ")");
      out.push_back("{");
      for (const auto& part : agg.key) {
         const std::string t = "uint" + std::to_string(8 * part.width) + "_t";
         out.push_back("    *((" + t + "*) (" + agg.scratch->name + " + " + part.offset + ")) = (" + t + ") (simd_agg_dict[" + std::to_string(g) + "] >> (8 * " + part.offset + "));");
      }
      out.push_back("    char* simd_agg_p = " + agg.fct + "(" + agg.obj + ", " + agg.scratch->name + ");");
      for (size_t s = 0; s < agg.sums.size(); ++s) {
         const auto& sum = agg.sums[s];
         const bool f = sum.kind == Kind::F8;
         const std::string t = f ? "double" : (sum.kind == Kind::I8 ? "int64_t" : "uint64_t");
         out.push_back("    *((" + t + "*) (simd_agg_p + " + sum.offset + ")) += (" + t + ") " + (f ? "_mm512_reduce_add_pd(" : "_mm512_reduce_add_epi64(") + accVar(s, g) + ");");
      }
      for (const auto& count : agg.counts) {
         out.push_back("    *((" + count.ctype + "*) (simd_agg_p + " + count.offset + ")) += (" + count.ctype + ") (" + count.step + ") * " + groupVar("simd_agg_cnt", g) + ";");
      }
      out.push_back("}");
   }
   out.push_back("for (int g = 0; g < " + K + "; ++g) { simd_agg_tdict[g] = simd_agg_dict[g]; }");
   out.push_back("simd_agg_tn = simd_agg_n;");
   return out;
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
