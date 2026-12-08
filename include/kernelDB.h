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
#pragma once

#include <assert.h>
#include <cxxabi.h>
#include <dirent.h>
#include <pthread.h>
#include <random>
#include <ctime>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <filesystem>
#include <sys/syscall.h>   /* For SYS_xxx definitions */
#include <sys/types.h>
#include <sys/mman.h>
#include <unistd.h>
#include <limits.h>
#include <dlfcn.h>
#include <stdexcept>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <iostream>
#include <fstream>
#include <list>
#include <map>
#include <set>
#include <unordered_set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <utility>
#include <shared_mutex>
#include <filesystem>
#include <ios>
#include <ctime>
#include <algorithm>
#include <regex>
#include <fcntl.h>
#include <sys/stat.h>
#include <link.h>

#include <hsa.h>
#include <hsa_ven_amd_aqlprofile.h>
#include <hsa_ven_amd_loader.h>
#include <amd_comgr/amd_comgr.h>
extern "C"{
#include "libdwarf.h"
#include "dwarf.h"
}

#define MISSING_SOURCE_INFO 0xffffffff

typedef struct {
    std::string isa_;
    uint32_t xccs_;
    uint32_t ses_;
    uint32_t cus_;
    uint32_t simds_;
    uint32_t wave_size_;
    uint32_t max_waves_;
}kdb_arch_descriptor_t;

// Structure to hold source location info
struct SourceLocation {
    std::string fileName;
    Dwarf_Unsigned lineNumber;
    Dwarf_Unsigned columnNumber;

    SourceLocation(const std::string& file = "", Dwarf_Unsigned line = 0, Dwarf_Unsigned col = 0)
        : fileName(file), lineNumber(line), columnNumber(col) {}
};

// Structure to hold kernel argument info (recursive for struct members)
struct KernelArgument {
    std::string name;
    std::string type_name;
    size_t size;          // Size in bytes
    size_t offset;        // Offset within parent struct (0 for top-level args)
    size_t alignment;     // Alignment requirement (relevant for top-level args)
    uint32_t position;    // Argument position, 0-based (0 for nested members)
    std::vector<KernelArgument> members;  // For struct types, contains member breakdown (recursive)

    KernelArgument(const std::string& n = "", const std::string& t = "",
                   size_t sz = 0, size_t off = 0, size_t align = 0, uint32_t pos = 0)
        : name(n), type_name(t), size(sz), offset(off), alignment(align), position(pos) {}
};

bool buildDwarfAddressMap(const char* filename, size_t offset, size_t hsaco_length, std::map<Dwarf_Addr, SourceLocation>& addressMap);
SourceLocation getSourceLocation(const std::map<Dwarf_Addr, SourceLocation>& addrMap, Dwarf_Addr addr);
__attribute__((visibility("default"))) bool getDisassembly(hsa_agent_t agent, const std::string& fileName, std::string& out);
bool getDisassemblyForSymbol(hsa_agent_t agent, const std::string& fileName, const std::string& symbolName, std::string& out);
// Agent-free variants: mcpu is the processor name passed to llvm-objdump --mcpu (e.g. "gfx90a").
__attribute__((visibility("default"))) bool getDisassembly(const std::string& mcpu, const std::string& fileName, std::string& out);
bool getDisassemblyForSymbol(const std::string& mcpu, const std::string& fileName, const std::string& symbolName, std::string& out);
// Disassembles [start, stop) of a code object; stop == 0 means to the end of the section.
bool getDisassemblyForRange(const std::string& mcpu, const std::string& fileName, uint64_t start, uint64_t stop, std::string& out);
// Create an empty temporary file under $TMPDIR (default /tmp) named <prefix>XXXXXX; its path goes to buf.
bool makeTempFile(const char* prefix, char* buf, size_t buflen);
bool invokeProgram(const std::string& programName, const std::vector<std::string>& params, const std::string& outputFileName);
std::string create_temp_file_segment(const std::string& filename, std::streamoff offset, std::streamsize length);
__attribute__((visibility("default"))) std::vector<std::string> extractCodeObjects(hsa_agent_t agent, const std::string& fileName);
// Agent-free variant: isas are full ISA names as getIsaList() returns them (e.g. "amdgcn-amd-amdhsa--gfx90a").
__attribute__((visibility("default"))) std::vector<std::string> extractCodeObjects(const std::vector<std::string>& isas, const std::string& fileName);
bool extractKernelArguments(const char* filename, size_t offset, size_t hsaco_length, std::map<std::string, std::vector<KernelArgument>>& kernelArgsMap, bool resolve_typedefs = false);


namespace kernelDB {

class basicBlock;

__attribute__((visibility("default"))) std::string demangleName(const char *name);
__attribute__((visibility("default"))) std::vector<std::string> getIsaList(hsa_agent_t agent);
// Processor name of an ISA name: "amdgcn-amd-amdhsa--gfx90a:xnack-" -> "gfx90a"; "gfx90a" -> "gfx90a".
__attribute__((visibility("default"))) std::string mcpuOfIsa(const std::string& isa);
// Full ISA name of a processor name: "gfx90a" -> "amdgcn-amd-amdhsa--gfx90a"; full names pass through.
__attribute__((visibility("default"))) std::string isaOfTarget(const std::string& target);
std::string getKernelName(const std::string& name);

typedef struct instruction_s{
    std::string prefix_;
    std::string type_;
    std::string size_;
    std::string inst_;
    std::vector<std::string> operands_;
    std::string disassembly_;
    uint64_t address_ = 0;
    uint32_t line_ = 0;
    uint32_t column_ = 0;
    size_t path_id_ = MISSING_SOURCE_INFO;
    std::string file_name_;
    basicBlock *block_ = nullptr;
}instruction_t;


enum parse_mode {
    BEGIN,
    KERNEL,
    BBLOCK,
    BRANCH
};


class __attribute__((visibility("default"))) basicBlock {
public:
    basicBlock();
    ~basicBlock() = default;
    void addInstruction(const instruction_t& instruction);
    const std::vector<instruction_t>& getInstructions();
    std::vector<instruction_t>& getModifiableInstructions();
private:
private:
    uint16_t block_id;
    std::string disassembly_;
    std::vector<instruction_t> instructions_;
    std::map<std::string, uint64_t> counts_;
    std::shared_mutex mutex_;
};


class __attribute__((visibility("default"))) CDNAKernel {
public:
    CDNAKernel(const std::string& name);
    ~CDNAKernel() = default;
    size_t addBlock(uint32_t global_index, std::unique_ptr<basicBlock> block);
    size_t getBlockCount();
    std::string getName() const { return name_;}
    const std::vector<std::unique_ptr<basicBlock>>& getBasicBlocks() const {return blocks_;}
    void addInstructionForLine(uint64_t, const instruction_t& instruction);
    void addLine(uint32_t line, const instruction_t& instruction);
    size_t addFileName(const std::string& name);
    void getLineNumbers(std::vector<uint32_t>& out);
    const std::vector<instruction_t>& getInstructionsForLine(uint32_t line);
    std::vector<instruction_t> getInstructionsForLine(uint32_t line, const std::string& match);
    std::string getFileName(size_t index) {assert(index <= file_names_.size()); return file_names_[index-1];}
    const basicBlock *getBasicBlock(uint32_t idx) { assert(idx < blocks_.size()); return blocks_[idx].get();}
    void getSourceCode(std::vector<std::string>& outputLines);
    std::string getDisassembly() {return disassembly_;}
    void printBlock(std::ostream& out, basicBlock *block, const std::string& label);
    void setArguments(const std::vector<KernelArgument>& args);
    const std::vector<KernelArgument>& getArguments() const;
    bool hasArguments() const;
    // Every disassembled instruction by ELF address, including branches and
    // operand-less instructions, which the basic blocks do not hold.
    void indexInstruction(const instruction_t& instruction);
    const std::map<uint64_t, instruction_t>& getInstructionIndex() const { return address_index_; }
    std::map<uint64_t, instruction_t>& getModifiableInstructionIndex() { return address_index_; }
private:
    std::map<uint64_t, instruction_t> address_index_;
    std::string name_;
    std::string disassembly_;
    std::vector<std::unique_ptr<basicBlock>> blocks_;
    std::map<uint32_t, std::vector<instruction_t>> line_map_;
    std::map<uint32_t, basicBlock *> block_map_;
    std::map<std::string, size_t> file_map_;
    std::vector<std::string> file_names_;
    std::shared_mutex mutex_;
    std::map<std::string, std::vector<std::string>> source_cache_;
    std::vector<KernelArgument> arguments_;
};

class __attribute__((visibility("default"))) kernelDB {
public:
    kernelDB(hsa_agent_t agent, const std::string& fileName);
    kernelDB(hsa_agent_t agent);
    // Agent-free: target is a processor or ISA name ("gfx90a", "amdgcn-amd-amdhsa--gfx90a").
    // Nothing here calls HSA, so no GPU and no hsa_init() are needed.
    kernelDB(const std::string& target, const std::string& fileName);
    // Agent-free with no file yet: add files with addFile(name, filter, lazy).
    explicit kernelDB(const std::string& target);
    ~kernelDB();
    bool getBasicBlocks(const std::string& name, std::vector<basicBlock>&);
    CDNAKernel& getKernel(const std::string& name);
    bool addFile(const std::string& name, hsa_agent_t agent, const std::string& strFilter, bool lazy = false);
    // Uses this instance's target: the ISA given to the agent-free constructor, else the agent's.
    bool addFile(const std::string& name, const std::string& strFilter, bool lazy = false);
    // Code-object files extracted for an added file (the file itself for a .hsaco).
    std::vector<std::string> getCodeObjectFiles(const std::string& name);
    bool parseDisassembly(const std::string& text);
    void mapDisassemblyToSource(hsa_agent_t agent, const char *elfFilePath);
    bool addKernel(std::unique_ptr<CDNAKernel> kernel);
    const std::vector<instruction_t>& getInstructionsForLine(const std::string& kernel_name, uint32_t line);
    std::vector<instruction_t> getInstructionsForLine(const std::string& kernel_name, uint32_t line, const std::string& match);
    void getKernels(std::vector<std::string>& out);
    kdb_arch_descriptor_t getArchitecture();
    void getKernelLines(const std::string& kernel, std::vector<uint32_t>& out);
    std::string getFileName(const std::string& kernel, size_t index);
    void getBlockMarkers(const std::string& disassembly, std::map<std::string, std::set<uint64_t>>& markers);
    static std::vector<amd_comgr_code_object_info_t> getCodeObjectInfo(hsa_agent_t agent, std::vector<uint8_t>& bits);
    static std::vector<amd_comgr_code_object_info_t> getCodeObjectInfo(const std::vector<std::string>& isas, std::vector<uint8_t>& bits);
    static void getElfSectionBits(const std::string &fileName, const std::string &sectionName, size_t& offset, std::vector<uint8_t>& sectionData );
    std::vector<KernelArgument> getKernelArguments(const std::string& kernel_name, bool resolve_typedefs = false);
    bool scanCodeObject(const std::string& co_file);
    bool hasKernel(const std::string& name);
private:
    bool addFileForIsas(const std::string& name, const std::vector<std::string>& isas, const std::string& strFilter, bool lazy);
    std::vector<std::string> targetIsas();
    std::string targetMcpu();
    bool scanCodeObjectForKernel(const std::string& co_file, const std::string& kernelName);
    // functionStarts: address -> name of the code object's function symbols. When given, a
    // "<name>:" line starts a kernel only at a function's address; other symbols (local labels,
    // as in Tensile assembly) continue the current kernel.
    bool parseDisassemblyForKernel(const std::string& text, const std::string& targetKernel,
                                   const std::map<uint64_t, std::string>* functionStarts = nullptr);
    /// Function symbols in .text of an ELF code object, by address.
    /// Function symbols in .text of an ELF code object, by address; sizes (st_size) if asked for.
    static std::map<uint64_t, std::string> getFunctionStartsFromElf(const std::string& fileName,
                                                                    std::map<uint64_t, uint64_t>* sizes = nullptr);
    /// Get kernel symbol names from a .hsaco ELF without disassembling (reads .symtab).
    static std::vector<std::string> getKernelNamesFromElf(const std::string& fileName);
    /// If kernel is lazy-loaded, disassemble its code object and fill kernels_; then remove from lazy set.
    void ensureKernelLoaded(const std::string& name);
    void buildLineMap(size_t offset, size_t hsaco_length, const char *elfFilePath);
    void extractArgumentsFromDwarf(hsa_agent_t agent, const char *elfFilePath, bool resolve_typedefs);
    void processKernelsWithAddressMap(const std::map<Dwarf_Addr, SourceLocation>& addrMap, const std::string& targetKernel = "");
    parse_mode getLineType(std::string& line);
    std::string extractKernelName(const std::string& line);
    static bool isBranch(const std::string& instruction);
private:
    std::map<std::string, std::unique_ptr<CDNAKernel>> kernels_;
    amd_comgr_data_t executable_;
    hsa_agent_t agent_;
    std::string isa_;     // set by the agent-free constructor; empty means "ask agent_"
    std::string fileName_;
    std::map<std::string, std::vector<std::string>> file_map_;
    std::set<std::string> scanned_code_objects_;
    // Function starts and sizes per code-object file, for lazy loads of many kernels from one file.
    std::map<std::string, std::pair<std::map<uint64_t, std::string>, std::map<uint64_t, uint64_t>>> function_starts_;
    std::mutex function_starts_mutex_;
    struct LazyKernelEntry {
        std::string hsaco_path;
        std::string logical_file;
        std::string elf_symbol;  // raw (mangled) ELF symbol name for --disassemble-symbols
    };
    /// Lazy-loaded kernels: canonical name -> entry. Filled by addFile(..., lazy=true).
    std::map<std::string, LazyKernelEntry> lazy_kernels_;
    /// Kernels currently being loaded — prevents concurrent disassembly of the same kernel.
    std::set<std::string> loading_kernels_;
    std::mutex loading_mutex_;
    std::condition_variable loading_cv_;
    std::shared_mutex mutex_;
};


static inline void ltrim(std::string &s) {
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) {
        return !std::isspace(ch);
    }));
}

// trim from end (in place)
static inline void rtrim(std::string &s) {
    s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char ch) {
        return !std::isspace(ch);
    }).base(), s.end());
}

// trim from both ends (in place)
static inline void trim(std::string &s) {
    ltrim(s);
    rtrim(s);
}

static inline size_t split(std::string const& s,
             std::vector<std::string> &container,
             const char * delimiter,
             bool keepBlankFields)
{
    size_t n = 0;
    std::string::const_iterator it = s.begin(), end = s.end(), first;
    for (first = it; it != end; ++it)
    {
        // Examine each character and if it matches the delimiter
        if (*delimiter == *it)
        {
            if (keepBlankFields || first != it)
            {
                // extract the current field from the string and
                // append the current field to the given container
                container.push_back(std::string(first, it));
                ++n;

                // skip the delimiter
                first = it + 1;
            }
            else
            {
                ++first;
            }
        }
    }
    if (keepBlankFields || first != it)
    {
        // extract the last field from the string and
        // append the last field to the given container
        container.push_back(std::string(first, it));
        ++n;
    }
    return n;
}
}//kernelDB
