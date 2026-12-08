/******************************************************************************
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*******************************************************************************/

// GPU-free test: kernelDB on an assembly kernel with local labels (asm_labels.s),
// eagerly and lazily, without an HSA agent. Usage: kdb_offline_test asm_labels_gfx90a.hsaco
// Exit status 0 when every instruction of asm_kernel is in its address index.

#include <cstdio>
#include "include/kernelDB.h"

static int check(kernelDB::kernelDB& db, const char* mode)
{
    // asm_labels.s: entry (named after a local alias by llvm-objdump), a loop label, a done label.
    const struct { uint64_t addr; const char* isa; } want[] = {
        {0x1400, "s_mov_b32"}, {0x1404, "s_sub_u32"}, {0x1408, "s_cmp_eq_u32"},
        {0x140c, "s_cbranch_scc0"}, {0x1410, "s_nop"}, {0x1414, "s_endpgm"}};
    int failures = 0;
    if (!db.hasKernel("asm_kernel"))
    {
        fprintf(stderr, "FAIL %s: no kernel asm_kernel\n", mode);
        return 1;
    }
    const auto& index = db.getKernel("asm_kernel").getInstructionIndex();
    for (const auto& w : want)
    {
        auto it = index.find(w.addr);
        if (it == index.end() || it->second.inst_ != w.isa)
        {
            fprintf(stderr, "FAIL %s: 0x%llx: expected %s, got %s\n", mode, (unsigned long long)w.addr, w.isa,
                    it == index.end() ? "nothing" : it->second.inst_.c_str());
            ++failures;
        }
    }
    std::vector<std::string> kernels;
    db.getKernels(kernels);
    if (kernels.size() != 1)
    {
        fprintf(stderr, "FAIL %s: %zu kernels (labels must not become kernels)\n", mode, kernels.size());
        ++failures;
    }
    if (!failures)
        fprintf(stderr, "PASS %s\n", mode);
    return failures;
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s asm_labels_gfx90a.hsaco\n", argv[0]);
        return 2;
    }
    kernelDB::kernelDB eager("gfx90a", argv[1]);
    int failures = check(eager, "eager");
    kernelDB::kernelDB lazy("gfx90a");
    if (!lazy.addFile(argv[1], "", true))
    {
        fprintf(stderr, "FAIL lazy: addFile\n");
        return 1;
    }
    lazy.getKernel("asm_kernel");   // loads it
    failures += check(lazy, "lazy");
    return failures ? 1 : 0;
}
