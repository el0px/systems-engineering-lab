cmake_minimum_required(VERSION 3.20)

project(DistributedScheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_executable(controller src/controller.cpp)
add_executable(worker src/worker.cpp)

target_include_directories(controller PRIVATE include)
target_include_directories(worker PRIVATE include)

target_compile_options(controller PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

target_compile_options(worker PRIVATE
    -Wall -Wextra -Wpedantic
)

target_link_libraries(controller PRIVATE Threads::Threads)
target_link_libraries(worker PRIVATE Threads::Threads)

option(DSCHED_ENABLE_OPENCL "Enable OpenCL on the worker" OFF)
if(DSCHED_ENABLE_OPENCL)
    find_package(OpenCL REQUIRED)
    target_compile_definitions(worker PRIVATE DSCHED_ENABLE_OPENCL=1)
    target_link_libraries(worker PRIVATE OpenCL::OpenCL)
endif()

option(DSCHED_ENABLE_CUDA "Enable the local CUDA device on the controller" OFF)
if(DSCHED_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    target_sources(controller PRIVATE src/cuda_backend.cu)
    # The target predates enable_language, so its CUDA defaults are set here.
    set_target_properties(controller PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    target_compile_definitions(controller PRIVATE DSCHED_ENABLE_CUDA=1)
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(name IN ITEMS heterogeneous_executor_test heterogeneous_worker_test
                          heterogeneous_protocol_test heterogeneous_runtime_test
                          heterogeneous_learning_test
                          contention_model_test
                          runtime_test network_test regression_test)
        add_executable(${name} tests/${name}.cpp)
        target_include_directories(${name} PRIVATE include)
        target_link_libraries(${name} PRIVATE Threads::Threads)
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
        if(NOT name STREQUAL "heterogeneous_worker_test")
            add_test(NAME ${name} COMMAND ${name})
        endif()
    endforeach()
endif()
