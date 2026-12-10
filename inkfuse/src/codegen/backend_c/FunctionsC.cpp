#include "BackendC.h"
namespace inkfuse {

/// C code that's dumped into global_runtime.h during initial runtime
/// code generation.
char* BackendC::runtime_functions = R"PRE(
struct InLiteralList {
    const char** start;
    uint64_t size;
};

bool in_strlist(const char* strlist, char* arg) {
    const struct InLiteralList* list = (const struct InLiteralList*) strlist;
    bool res = false;
    for (uint64_t k = 0; k < list->size; ++k) {
        res |= (strcmp(list->start[k], arg) == 0);
    }
    return res;
}

bool not_like_tokens(const char* strlist, char* arg) {
    const struct InLiteralList* literal_list = (const struct InLiteralList*) strlist;

    // Iterate through each token in the literal list
    for (uint64_t i = 0; i < literal_list->size; i++) {
        const char* token = literal_list->start[i];

        // Check if the token is found in the argument
        char* token_in_arg = strstr(arg, token);

        // If the token is not found in the argument, return true 
        if (token_in_arg == NULL) {
            return true;
        }

        // Move the argument pointer to the character after the token
        arg = token_in_arg + strlen(token);
    }

    // If all tokens were found in the argument, return false 
    return false;
}

// Term project (TPC-H 22 queries).
// SQL LIKE with % wildcards only. The list holds the pieces of the pattern between the wildcards:
// 'a%b%c' is {"a", "b", "c"}, a leading or trailing % gives an empty first or last piece, no % one piece.
bool like_pattern(const char* strlist, char* arg) {
    const struct InLiteralList* list = (const struct InLiteralList*) strlist;
    const uint64_t n = list->size;
    if (n == 1) {
        return strcmp(list->start[0], arg) == 0;
    }
    // The first piece is a prefix.
    const size_t first_len = strlen(list->start[0]);
    if (strncmp(arg, list->start[0], first_len) != 0) {
        return false;
    }
    const char* rest = arg + first_len;
    // The pieces in the middle follow in this order.
    for (uint64_t i = 1; i + 1 < n; i++) {
        const char* found = strstr(rest, list->start[i]);
        if (found == NULL) {
            return false;
        }
        rest = found + strlen(list->start[i]);
    }
    // The last piece is a suffix of what is left.
    const size_t last_len = strlen(list->start[n - 1]);
    const size_t rest_len = strlen(rest);
    return rest_len >= last_len && strcmp(rest + rest_len - last_len, list->start[n - 1]) == 0;
}

bool not_like_pattern(const char* strlist, char* arg) {
    return !like_pattern(strlist, arg);
}

// Does arg start with one of the strings of the list?
bool prefix_in_strlist(const char* strlist, char* arg) {
    const struct InLiteralList* list = (const struct InLiteralList*) strlist;
    bool res = false;
    for (uint64_t k = 0; k < list->size; ++k) {
        res |= (strncmp(arg, list->start[k], strlen(list->start[k])) == 0);
    }
    return res;
}

// The first len characters of arg as a decimal number.
int32_t prefix_to_int(int32_t len, char* arg) {
    int32_t res = 0;
    for (int32_t k = 0; k < len && arg[k] >= '0' && arg[k] <= '9'; ++k) {
        res = 10 * res + (arg[k] - '0');
    }
    return res;
}

// A part of a date (days since 1970-01-01): 0 year, 1 month, 2 day. Days to civil date after H. Hinnant.
int32_t date_part(int32_t part, int32_t days) {
    const int32_t z = days + 719468;
    const int32_t era = (z >= 0 ? z : z - 146096) / 146097;
    const int32_t doe = z - era * 146097;
    const int32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int32_t mp = (5 * doy + 2) / 153;
    const int32_t month = mp < 10 ? mp + 3 : mp - 9;
    if (part == 0) {
        return yoe + era * 400 + (month <= 2);
    }
    return part == 1 ? month : doy - (153 * mp + 2) / 5 + 1;
}
)PRE";
};
