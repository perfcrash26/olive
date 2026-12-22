// State promotion (promote.cpp): a unit's IR from the lift's state form to SSA form, guest state in values, Get / Put
// only where Cpu must be canonical, state maps on the Marks.
#pragma once
#include <string>

#include "jit/funit/ir.h"

namespace x86 {
namespace funit {

// false (*err: why): the result did not verify (f is left in SSA form, unusable)
bool promote(IrFunc &f, std::string *err);

}  // namespace funit
}  // namespace x86
