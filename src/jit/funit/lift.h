// x86 -> function-unit IR (ir.h): one guest function (funit/discover.h) at a time, block by block. The common
// integer instructions become IR; everything else becomes Interp (the interpreter runs it), so a function always
// lifts completely and exactly.
#pragma once
#include "jit/funit/discover.h"
#include "jit/funit/ir.h"

namespace x86 {
namespace funit {

// false: a block's bytes could not be decoded (the function map changed under it)
bool lift(const Function &fn, const CodeBytes &code, IrFunc &out);

}  // namespace funit
}  // namespace x86
