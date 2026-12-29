// Modified by the PocketVina authors.
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <wrapcl.h>
#include <iostream>
#include <vector>

//https://stackoverflow.com/questions/24326432/convenient-way-to-show-opencl-error-codes
const char* getErrorString(cl_int error)
{
    switch (error) {
        // run-time and JIT compiler errors
    case 0: return "CL_SUCCESS";
    case -1: return "CL_DEVICE_NOT_FOUND";
    case -2: return "CL_DEVICE_NOT_AVAILABLE";
    case -3: return "CL_COMPILER_NOT_AVAILABLE";
    case -4: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case -5: return "CL_OUT_OF_RESOURCES";
    case -6: return "CL_OUT_OF_HOST_MEMORY";
    case -7: return "CL_PROFILING_INFO_NOT_AVAILABLE";
    case -8: return "CL_MEM_COPY_OVERLAP";
    case -9: return "CL_IMAGE_FORMAT_MISMATCH";
    case -10: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
    case -11: return "CL_BUILD_PROGRAM_FAILURE";
    case -12: return "CL_MAP_FAILURE";
    case -13: return "CL_MISALIGNED_SUB_BUFFER_OFFSET";
    case -14: return "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST";
    case -15: return "CL_COMPILE_PROGRAM_FAILURE";
    case -16: return "CL_LINKER_NOT_AVAILABLE";
    case -17: return "CL_LINK_PROGRAM_FAILURE";
    case -18: return "CL_DEVICE_PARTITION_FAILED";
    case -19: return "CL_KERNEL_ARG_INFO_NOT_AVAILABLE";

        // compile-time errors
    case -30: return "CL_INVALID_VALUE";
    case -31: return "CL_INVALID_DEVICE_TYPE";
    case -32: return "CL_INVALID_PLATFORM";
    case -33: return "CL_INVALID_DEVICE";
    case -34: return "CL_INVALID_CONTEXT";
    case -35: return "CL_INVALID_QUEUE_PROPERTIES";
    case -36: return "CL_INVALID_COMMAND_QUEUE";
    case -37: return "CL_INVALID_HOST_PTR";
    case -38: return "CL_INVALID_MEM_OBJECT";
    case -39: return "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR";
    case -40: return "CL_INVALID_IMAGE_SIZE";
    case -41: return "CL_INVALID_SAMPLER";
    case -42: return "CL_INVALID_BINARY";
    case -43: return "CL_INVALID_BUILD_OPTIONS";
    case -44: return "CL_INVALID_PROGRAM";
    case -45: return "CL_INVALID_PROGRAM_EXECUTABLE";
    case -46: return "CL_INVALID_KERNEL_NAME";
    case -47: return "CL_INVALID_KERNEL_DEFINITION";
    case -48: return "CL_INVALID_KERNEL";
    case -49: return "CL_INVALID_ARG_INDEX";
    case -50: return "CL_INVALID_ARG_VALUE";
    case -51: return "CL_INVALID_ARG_SIZE";
    case -52: return "CL_INVALID_KERNEL_ARGS";
    case -53: return "CL_INVALID_WORK_DIMENSION";
    case -54: return "CL_INVALID_WORK_GROUP_SIZE";
    case -55: return "CL_INVALID_WORK_ITEM_SIZE";
    case -56: return "CL_INVALID_GLOBAL_OFFSET";
    case -57: return "CL_INVALID_EVENT_WAIT_LIST";
    case -58: return "CL_INVALID_EVENT";
    case -59: return "CL_INVALID_OPERATION";
    case -60: return "CL_INVALID_GL_OBJECT";
    case -61: return "CL_INVALID_BUFFER_SIZE";
    case -62: return "CL_INVALID_MIP_LEVEL";
    case -63: return "CL_INVALID_GLOBAL_WORK_SIZE";
    case -64: return "CL_INVALID_PROPERTY";
    case -65: return "CL_INVALID_IMAGE_DESCRIPTOR";
    case -66: return "CL_INVALID_COMPILER_OPTIONS";
    case -67: return "CL_INVALID_LINKER_OPTIONS";
    case -68: return "CL_INVALID_DEVICE_PARTITION_COUNT";

        // extension errors
    case -1000: return "CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR";
    case -1001: return "CL_PLATFORM_NOT_FOUND_KHR";
    case -1002: return "CL_INVALID_D3D10_DEVICE_KHR";
    case -1003: return "CL_INVALID_D3D10_RESOURCE_KHR";
    case -1004: return "CL_D3D10_RESOURCE_ALREADY_ACQUIRED_KHR";
    case -1005: return "CL_D3D10_RESOURCE_NOT_ACQUIRED_KHR";
    default: return "Unknown OpenCL error";
    }
}

void checkErr(cl_int err) {
    if (CL_SUCCESS != err) {
        std::cout << "\nErr" << err << ":" << getErrorString(err) << std::endl;
        exit(-1);
    }
}

static std::string platform_info(cl_platform_id platform, cl_platform_info field) {
    size_t size;
    checkErr(clGetPlatformInfo(platform, field, 0, nullptr, &size));
    std::string value(size, '\0');
    checkErr(clGetPlatformInfo(platform, field, size, value.data(), nullptr));
    if (!value.empty() && value.back() == '\0') value.pop_back();
    return value;
}

static std::string platform_vendor(cl_platform_id platform) {
    const auto description = platform_info(platform, CL_PLATFORM_NAME) + " " +
                             platform_info(platform, CL_PLATFORM_VENDOR);
    if (description.find("NVIDIA") != std::string::npos) return "nvidia";
    if (description.find("AMD") != std::string::npos ||
        description.find("Advanced Micro Devices") != std::string::npos) return "amd";
    if (description.find("Apple") != std::string::npos) return "apple";
    if (description.find("Intel") != std::string::npos) return "intel";
    return "";
}

static int priority(const std::string& vendor) {
#if defined(APPLE_PLATFORM)
    return vendor == "apple";
#elif defined(NVIDIA_PLATFORM)
    return vendor == "nvidia";
#elif defined(AMD_PLATFORM)
    return vendor == "amd";
#elif defined(INTEL_CPU_PLATFORM) || defined(INTEL_GPU_PLATFORM)
    return vendor == "intel";
#elif defined(OPENCL_LINUX_GPU)
    return vendor == "nvidia" ? 2 : vendor == "amd";
#else
    return !vendor.empty();
#endif
}

// Mesa's Rusticl platform identifies Mesa, not the vendor of each GPU.
static cl_device_id find_amd_gpu(cl_platform_id platform) {
    cl_uint count = 0;
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &count) != CL_SUCCESS || !count) return nullptr;
    std::vector<cl_device_id> devices(count);
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr) != CL_SUCCESS) return nullptr;
    for (auto device : devices) {
        cl_uint vendor_id = 0;
        if (clGetDeviceInfo(device, CL_DEVICE_VENDOR_ID, sizeof(vendor_id), &vendor_id, nullptr) == CL_SUCCESS &&
            vendor_id == 0x1002) return device;
    }
    return nullptr;
}

OpenCLSession::OpenCLSession() {
    const char* value = std::getenv("POCKETVINA_GPU_VENDOR");
    const std::string requested = value && *value ? value : "auto";
    if (requested != "auto" && requested != "nvidia" && requested != "amd" && requested != "apple") {
        std::cerr << "Invalid POCKETVINA_GPU_VENDOR '" << requested
                  << "'. Choose auto, nvidia, amd or apple." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    cl_uint count = 0;
    checkErr(clGetPlatformIDs(0, nullptr, &count));
    std::vector<cl_platform_id> platforms(count);
    if (count) checkErr(clGetPlatformIDs(count, platforms.data(), nullptr));
#ifdef INTEL_CPU_PLATFORM
    constexpr auto type = CL_DEVICE_TYPE_CPU;
#else
    constexpr auto type = CL_DEVICE_TYPE_GPU;
#endif
    // An ICD can be installed without a usable GPU. Rank only devices we can actually open.
    int best = 0;
    for (auto platform : platforms) {
        auto vendor = platform_vendor(platform);
        cl_device_id device = nullptr;
        // Keep automatic selection unchanged on vendor-neutral platforms.
        if (vendor.empty() && requested == "amd" && type == CL_DEVICE_TYPE_GPU && priority("amd") > best) {
            device = find_amd_gpu(platform);
            if (!device) continue;
            vendor = "amd";
        }
        if (requested != "auto" && requested != vendor) continue;
        const int rank = priority(vendor);
        if (rank <= best) continue;
        if (!device && clGetDeviceIDs(platform, type, 1, &device, nullptr) != CL_SUCCESS) continue;
        platform_ = platform;
        device_ = device;
        best = rank;
        amd_ = vendor == "amd";
#ifdef OPENCL_1_2
        use_cl12_ = true;
#else
        use_cl12_ = amd_;
#endif
    }
    if (!device_) {
        std::cerr << "No matching OpenCL device (POCKETVINA_GPU_VENDOR=" << requested << ")" << std::endl;
        checkErr(CL_DEVICE_NOT_FOUND);
    }

    size_t size;
    checkErr(clGetDeviceInfo(device_, CL_DEVICE_NAME, 0, nullptr, &size));
    std::vector<char> name(size);
    checkErr(clGetDeviceInfo(device_, CL_DEVICE_NAME, size, name.data(), nullptr));
    std::cout << "GPU Platform: " << platform_info(platform_, CL_PLATFORM_NAME)
              << "\nGPU Device: " << name.data() << std::flush;

    cl_context_properties properties[] = {CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform_), 0};
    cl_int err;
    context_ = clCreateContext(properties, 1, &device_, nullptr, nullptr, &err);
    checkErr(err);
#ifndef OPENCL_1_2
    if (!use_cl12_)
        queue_ = clCreateCommandQueueWithProperties(context_, device_, nullptr, &err);
    else
#endif
        queue_ = clCreateCommandQueue(context_, device_, 0, &err);
    checkErr(err);
}

OpenCLSession::~OpenCLSession() {
    clReleaseCommandQueue(queue_);
    clReleaseContext(context_);
}

void OpenCLSession::build(cl_program program, const std::string& include_path) const {
    std::string options = "-I " + include_path;
    if (!use_cl12_) options += " -Werror";
    options += " -cl-single-precision-constant -cl-unsafe-math-optimizations";
#ifdef LARGE_BOX
    options += " -DLARGE_BOX";
#else
    options += " -DSMALL_BOX";
#endif
#ifdef OPENCL_2_0
    const char* standard = use_cl12_ ? "1.2" : "2.0";
#else
    const char* standard = use_cl12_ ? "1.2" : "3.0";
#endif
    options += std::string(" -cl-mad-enable -cl-std=CL") + standard;
    std::cout << "\nOpenCL version: " << standard << std::endl;
    const auto err = clBuildProgram(program, 1, &device_, options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t size;
        checkErr(clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size));
        std::vector<char> log(size + 1);
        checkErr(clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr));
        std::cerr << "OpenCL build failed\n" << log.data() << std::endl;
        checkErr(err);
    }
}

cl_int SetupKernel(cl_kernel* kernels, cl_program* programs, size_t num_kernel, const char kernel_name[][50]) {
    cl_int err;
    for (int i = 0; i < num_kernel; i++) {
        kernels[i] = clCreateKernel(programs[i], kernel_name[i], &err);
        if (err != CL_SUCCESS) {
            for (size_t j = 0; j < i; ++j) checkErr(clReleaseKernel(kernels[j]));
            return err;
        }
    }
    return CL_SUCCESS;
}

void CreateDeviceBuffer(cl_mem* mem, cl_mem_flags flag, size_t size, cl_context context) {
    cl_int err;
    *mem = clCreateBuffer(context, flag, size, NULL, &err); checkErr(err);
}

void SetKernelArg(cl_kernel kernel, cl_uint num, size_t size, const void *ptr) {
    cl_int err;
    err = clSetKernelArg(kernel, num, size, ptr); checkErr(err);
}
