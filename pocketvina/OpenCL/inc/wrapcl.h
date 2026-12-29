#pragma once
#include "commonMacros.h"

void checkErr(cl_int err);

// One OpenCL device, context and command queue per engine invocation.
class OpenCLSession {
public:
    OpenCLSession();
    ~OpenCLSession();
    OpenCLSession(const OpenCLSession&) = delete;
    OpenCLSession& operator=(const OpenCLSession&) = delete;

    cl_platform_id platform() const { return platform_; }
    cl_device_id device() const { return device_; }
    bool is_amd() const { return amd_; }
    cl_context context() const { return context_; }
    cl_command_queue queue() const { return queue_; }
    void build(cl_program program, const std::string& include_path) const;

private:
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context context_;
    cl_command_queue queue_;
    bool amd_ = false;
    bool use_cl12_;
};

// On failure release any kernels already created. Programs remain owned by the caller.
cl_int SetupKernel(cl_kernel* kernels, cl_program* programs, size_t num_kernel, const char kernel_name[][50]);
void CreateDeviceBuffer(cl_mem* mem, cl_mem_flags flag, size_t size, cl_context context);
void SetKernelArg(cl_kernel kernel, cl_uint num, size_t size, const void* ptr);
