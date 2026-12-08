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

#include <iostream>
#include <sstream>
#include "include/kernelDB.h"

std::vector<std::string> disassembly_params = {"-d", "--arch-name=amdgcn"};

void readFileToString(const std::string& filename, std::string& content) {
    std::ifstream file(filename, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Get file size
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Read file contents into string
    content.resize(size, ' ');
    file.read(&content[0], size);

    file.close();
    return;
}


std::string init_disassembler_path()
{
    const char *path = getenv("ROCM_PATH");
    std::string result;
    if (path)
        result = std::string(path) + "/llvm/bin/llvm-objdump";
    else
        result = "/opt/rocm/llvm/bin/llvm-objdump";
    return result;
}

std::string disassembler = init_disassembler_path();

bool makeTempFile(const char* prefix, char* buf, size_t buflen)
{
    const char* dir = getenv("TMPDIR");
    if (!dir || !dir[0])
        dir = "/tmp";
    if (snprintf(buf, buflen, "%s/%sXXXXXX", dir, prefix) >= (int)buflen)
        return false;
    int fd = mkstemp(buf);
    if (fd < 0)
        return false;
    close(fd);
    return true;
}

bool getDisassembly(hsa_agent_t agent, const std::string& fileName, std::string& out)
{
    char name[64];
    memset(name, 0, sizeof(name));
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS)
        return false;
    return getDisassembly(std::string(name), fileName, out);
}

bool getDisassembly(const std::string& mcpu, const std::string& fileName, std::string& out)
{
    if (mcpu.empty())
        return false;
    std::vector<std::string> parms = disassembly_params;
    parms.push_back("--mcpu=" + mcpu);
    parms.push_back(fileName);
    char temp_template[PATH_MAX];
    if (!makeTempFile("kdb_dis_", temp_template, sizeof(temp_template)))
        throw std::runtime_error("Failed to create temporary file");
    if (invokeProgram(disassembler, parms, temp_template))
    {
        readFileToString(temp_template, out);
        unlink(temp_template);
        return out.length() != 0;
    }
    unlink(temp_template);
    return false;
}

bool getDisassemblyForSymbol(hsa_agent_t agent, const std::string& fileName,
                             const std::string& symbolName, std::string& out)
{
    char name[64];
    memset(name, 0, sizeof(name));
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS)
        return false;
    return getDisassemblyForSymbol(std::string(name), fileName, symbolName, out);
}

bool getDisassemblyForSymbol(const std::string& mcpu, const std::string& fileName,
                             const std::string& symbolName, std::string& out)
{
    if (mcpu.empty())
        return false;
    // Use --disassemble-symbols to extract only the requested kernel.
    std::vector<std::string> parms = {"--arch-name=amdgcn"};
    parms.push_back("--mcpu=" + mcpu);
    parms.push_back("--disassemble-symbols=" + symbolName);
    parms.push_back(fileName);

    char temp_template[PATH_MAX];
    if (!makeTempFile("kdb_dis_", temp_template, sizeof(temp_template)))
        throw std::runtime_error("Failed to create temporary file");

    if (invokeProgram(disassembler, parms, temp_template))
    {
        readFileToString(temp_template, out);
        unlink(temp_template);
        return out.length() != 0;
    }
    unlink(temp_template);
    return false;
}

bool getDisassemblyForRange(const std::string& mcpu, const std::string& fileName, uint64_t start, uint64_t stop,
                            std::string& out)
{
    if (mcpu.empty())
        return false;
    char buf[64];
    std::vector<std::string> parms = disassembly_params;
    parms.push_back("--mcpu=" + mcpu);
    snprintf(buf, sizeof(buf), "--start-address=0x%llx", static_cast<unsigned long long>(start));
    parms.push_back(buf);
    if (stop)
    {
        snprintf(buf, sizeof(buf), "--stop-address=0x%llx", static_cast<unsigned long long>(stop));
        parms.push_back(buf);
    }
    parms.push_back(fileName);

    char temp_template[PATH_MAX];
    if (!makeTempFile("kdb_dis_", temp_template, sizeof(temp_template)))
        throw std::runtime_error("Failed to create temporary file");
    if (invokeProgram(disassembler, parms, temp_template))
    {
        readFileToString(temp_template, out);
        unlink(temp_template);
        return out.length() != 0;
    }
    unlink(temp_template);
    return false;
}

bool invokeProgram(const std::string& programName, const std::vector<std::string>& params, const std::string& outputFileName) {
    // Construct the command string with shell-safe quoting.
    // Parameters are single-quoted so kernel names containing parentheses,
    // spaces, or other shell metacharacters are passed through safely.
    std::stringstream command;
    command << programName;
    for (const auto& param : params) {
        std::string escaped = param;
        size_t pos = 0;
        while ((pos = escaped.find('\'', pos)) != std::string::npos) {
            escaped.replace(pos, 1, "'\\''");
            pos += 4;
        }
        command << " '" << escaped << "'";
    }
    // Redirect stdout to outputFileName
    command << " > " << outputFileName;

    // Execute the command synchronously using popen
    // Note: popen is used here to ensure compatibility with POSIX systems
    FILE* pipe = popen(command.str().c_str(), "r");
    if (!pipe) {
        throw std::runtime_error("Failed to execute command: " + command.str());
    }

    // Since we're redirecting stdout to a file, we don't need to read from the pipe
    // Just wait for the command to finish
    int returnCode = pclose(pipe);
    if (returnCode != 0) {
        // Non-zero return code indicates failure
        throw std::runtime_error("Command failed with return code: " + std::to_string(returnCode));
    }

    // Verify the output file was created
    std::ifstream outputFile(outputFileName);
    if (!outputFile.good()) {
        throw std::runtime_error("Output file was not created or is inaccessible: " + outputFileName);
    }
    outputFile.close();

    return true;
}
