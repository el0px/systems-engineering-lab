#include "heterogeneous_protocol.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>

std::size_t passed = 0;

void require(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void test(
    const std::string& name,
    Function function
) {
    function();

    ++passed;

    std::cout
        << "[PASS] "
        << name
        << '\n';
}

template <typename Function>
void require_rejected(Function function) {
    bool rejected = false;

    try {
        function();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Malformed input was accepted"
    );
}

int main() {
    try {
        HeterogeneousTask concurrent{
            42,
            TaskType::SUM_RANGE,
            1,
            1000000000ULL,
            50000000ULL,
            ComputeBackend::OPENCL
        };

        HeterogeneousTask cpu_only{
            43,
            TaskType::SUM_RANGE,
            1,
            1000000ULL,
            1000000ULL,
            ComputeBackend::CPU
        };

        HeterogeneousTask gpu_only{
            44,
            TaskType::SUM_RANGE,
            1,
            1000000ULL,
            0,
            ComputeBackend::CUDA
        };

        HeterogeneousTaskResult result{
            42,
            500000000500000000ULL,
            2500000,
            7500000,
            7100000,
            7600000
        };

        NodeCapabilities capabilities{
            HETEROGENEOUS_PROTOCOL_VERSION,
            "remote-node",
            {
                {
                    ComputeBackend::CPU,
                    "AMD Ryzen 5 3600",
                    12,
                    32500000000ULL,
                    true
                },
                {
                    ComputeBackend::OPENCL,
                    "AMD Radeon RX 580",
                    36,
                    8589934592ULL,
                    true
                }
            }
        };

        test("Legacy CPU task compatibility", [&]() {
            Task original{
                100,
                TaskType::SUM_RANGE,
                1,
                1000
            };

            auto bytes = serialize_task(original);
            auto decoded = deserialize_task(bytes);

            require(
                bytes.size() == 28,
                "Legacy task size changed"
            );

            require(
                decoded.id == original.id &&
                decoded.type == original.type &&
                decoded.start == original.start &&
                decoded.end == original.end,
                "Legacy task round-trip failed"
            );
        });

        test("Legacy CPU result compatibility", [&]() {
            TaskResult original{
                100,
                500500,
                123456
            };

            auto bytes = serialize_result(original);
            auto decoded = deserialize_result(bytes);

            require(
                bytes.size() == 24 &&
                decoded.task_id == original.task_id &&
                decoded.result == original.result &&
                decoded.execution_time_ns ==
                    original.execution_time_ns,
                "Legacy result round-trip failed"
            );
        });

        test("All message headers", [&]() {
            for (uint32_t i = 1; i <= 10; ++i) {
                MessageHeader original{
                    static_cast<MessageType>(i),
                    40
                };

                auto bytes =
                    serialize_header(original);

                auto decoded =
                    deserialize_header(bytes);

                require(
                    bytes.size() == HEADER_SIZE &&
                    decoded.type == original.type &&
                    decoded.payload_size == 40,
                    "Header round-trip failed"
                );
            }
        });

        test("Reject unknown message type", [&]() {
            std::vector<uint8_t> bytes;

            write_u32(bytes, 999);
            write_u32(bytes, 0);

            require_rejected([&]() {
                deserialize_header(bytes);
            });
        });

        test("Reject oversized payload", [&]() {
            std::vector<uint8_t> bytes;

            write_u32(bytes, 9);

            write_u32(
                bytes,
                MAX_PAYLOAD_SIZE + 1
            );

            require_rejected([&]() {
                deserialize_header(bytes);
            });
        });

        test("Big-endian integer encoding", [&]() {
            std::vector<uint8_t> bytes;

            write_u64(
                bytes,
                0x0102030405060708ULL
            );

            for (std::size_t i = 0; i < 8; ++i) {
                require(
                    bytes[i] == i + 1,
                    "Incorrect byte order"
                );
            }

            std::size_t offset = 0;

            require(
                read_u64(bytes, offset) ==
                    0x0102030405060708ULL,
                "Integer decoding failed"
            );
        });

        test("Reject truncated integer", [&]() {
            std::vector<uint8_t> bytes{1, 2, 3};

            std::size_t offset = 0;

            require_rejected([&]() {
                read_u64(bytes, offset);
            });
        });

        test("Capability round-trip", [&]() {
            auto bytes =
                serialize_node_capabilities(
                    capabilities
                );

            auto decoded =
                deserialize_node_capabilities(
                    bytes
                );

            require(
                decoded.protocol_version ==
                    capabilities.protocol_version &&
                decoded.hostname ==
                    capabilities.hostname &&
                decoded.devices.size() ==
                    capabilities.devices.size(),
                "Capability header mismatch"
            );

            for (std::size_t i = 0;
                 i < decoded.devices.size();
                 ++i) {

                const auto& a =
                    capabilities.devices[i];

                const auto& b =
                    decoded.devices[i];

                require(
                    a.backend == b.backend &&
                    a.name == b.name &&
                    a.compute_units ==
                        b.compute_units &&
                    a.memory_bytes ==
                        b.memory_bytes &&
                    a.available == b.available,
                    "Device capability mismatch"
                );
            }
        });

        test("Unavailable GPU capability", [&]() {
            auto modified = capabilities;

            modified.devices[1].available = false;

            auto decoded =
                deserialize_node_capabilities(
                    serialize_node_capabilities(
                        modified
                    )
                );

            require(
                !decoded.devices[1].available,
                "Availability flag lost"
            );
        });

        test("Reject unsupported version", [&]() {
            auto bytes =
                serialize_node_capabilities(
                    capabilities
                );

            bytes[3] = 99;

            require_rejected([&]() {
                deserialize_node_capabilities(bytes);
            });
        });

        test("Reject duplicate backend", [&]() {
            auto modified = capabilities;

            modified.devices.push_back(
                modified.devices[1]
            );

            require_rejected([&]() {
                serialize_node_capabilities(
                    modified
                );
            });
        });

        test("Reject missing CPU capability", [&]() {
            auto modified = capabilities;

            modified.devices.erase(
                modified.devices.begin()
            );

            require_rejected([&]() {
                serialize_node_capabilities(
                    modified
                );
            });
        });

        test("Reject invalid availability flag", [&]() {
            auto bytes =
                serialize_node_capabilities(
                    capabilities
                );

            bytes.back() = 2;

            require_rejected([&]() {
                deserialize_node_capabilities(bytes);
            });
        });

        test("Reject truncated capability packets", [&]() {
            auto bytes =
                serialize_node_capabilities(
                    capabilities
                );

            for (std::size_t size = 0;
                 size < bytes.size();
                 ++size) {

                std::vector<uint8_t> truncated(
                    bytes.begin(),
                    bytes.begin() + size
                );

                require_rejected([&]() {
                    deserialize_node_capabilities(
                        truncated
                    );
                });
            }
        });

        test("Reject trailing capability data", [&]() {
            auto bytes =
                serialize_node_capabilities(
                    capabilities
                );

            bytes.push_back(0);

            require_rejected([&]() {
                deserialize_node_capabilities(bytes);
            });
        });

        test("Heterogeneous task round-trip", [&]() {
            for (const auto& original :
                 {concurrent, cpu_only, gpu_only}) {

                auto bytes =
                    serialize_heterogeneous_task(
                        original
                    );

                auto decoded =
                    deserialize_heterogeneous_task(
                        bytes
                    );

                require(
                    bytes.size() ==
                        HETEROGENEOUS_TASK_SIZE &&
                    decoded.id == original.id &&
                    decoded.type == original.type &&
                    decoded.start == original.start &&
                    decoded.end == original.end &&
                    decoded.cpu_iterations ==
                        original.cpu_iterations &&
                    decoded.gpu_backend ==
                        original.gpu_backend,
                    "Task round-trip failed"
                );
            }
        });

        test("Execution mode classification", [&]() {
            require(
                execution_mode(cpu_only) ==
                    NodeExecutionMode::CPU_ONLY,
                "Incorrect CPU-only mode"
            );

            require(
                execution_mode(gpu_only) ==
                    NodeExecutionMode::GPU_ONLY,
                "Incorrect GPU-only mode"
            );

            require(
                execution_mode(concurrent) ==
                    NodeExecutionMode::CONCURRENT,
                "Incorrect concurrent mode"
            );
        });

        test("Workload conservation", [&]() {
            require(
                heterogeneous_gpu_iterations(
                    concurrent
                ) == 950000000ULL,
                "Incorrect GPU allocation"
            );

            require(
                heterogeneous_gpu_iterations(
                    cpu_only
                ) == 0,
                "CPU-only task has GPU work"
            );

            require(
                heterogeneous_gpu_iterations(
                    gpu_only
                ) == 1000000ULL,
                "Incorrect GPU-only allocation"
            );
        });

        test("Reject invalid task range", [&]() {
            auto modified = concurrent;

            modified.start = modified.end + 1;

            require_rejected([&]() {
                serialize_heterogeneous_task(
                    modified
                );
            });
        });

        test("Reject excessive CPU allocation", [&]() {
            auto modified = concurrent;

            modified.cpu_iterations =
                1000000001ULL;

            require_rejected([&]() {
                serialize_heterogeneous_task(
                    modified
                );
            });
        });

        test("Reject invalid GPU backend", [&]() {
            auto modified = concurrent;

            modified.gpu_backend =
                static_cast<ComputeBackend>(999);

            require_rejected([&]() {
                serialize_heterogeneous_task(
                    modified
                );
            });
        });

        test("Reject GPU work on CPU backend", [&]() {
            auto modified = concurrent;

            modified.gpu_backend =
                ComputeBackend::CPU;

            require_rejected([&]() {
                serialize_heterogeneous_task(
                    modified
                );
            });
        });

        test("Reject noncanonical CPU-only task", [&]() {
            auto modified = cpu_only;

            modified.gpu_backend =
                ComputeBackend::CUDA;

            require_rejected([&]() {
                serialize_heterogeneous_task(
                    modified
                );
            });
        });

        test("Reject malformed task payload", [&]() {
            auto bytes =
                serialize_heterogeneous_task(
                    concurrent
                );

            bytes.pop_back();

            require_rejected([&]() {
                deserialize_heterogeneous_task(
                    bytes
                );
            });
        });

        test("Heterogeneous result round-trip", [&]() {
            auto bytes =
                serialize_heterogeneous_result(
                    result
                );

            auto decoded =
                deserialize_heterogeneous_result(
                    bytes
                );

            require(
                bytes.size() ==
                    HETEROGENEOUS_RESULT_SIZE &&
                decoded.task_id == result.task_id &&
                decoded.result == result.result &&
                decoded.cpu_execution_ns ==
                    result.cpu_execution_ns &&
                decoded.gpu_execution_ns ==
                    result.gpu_execution_ns &&
                decoded.gpu_kernel_ns ==
                    result.gpu_kernel_ns &&
                decoded.total_execution_ns ==
                    result.total_execution_ns,
                "Result round-trip failed"
            );

            validate_result_for_task(
                concurrent,
                decoded
            );
        });

        test("CPU-only result validation", [&]() {
            HeterogeneousTaskResult cpu_result{
                cpu_only.id,
                500000500000ULL,
                100000,
                0,
                0,
                110000
            };

            validate_result_for_task(
                cpu_only,
                cpu_result
            );
        });

        test("GPU-only result validation", [&]() {
            HeterogeneousTaskResult gpu_result{
                gpu_only.id,
                500000500000ULL,
                0,
                150000,
                50000,
                160000
            };

            validate_result_for_task(
                gpu_only,
                gpu_result
            );
        });

        test("Reject incorrect computation", [&]() {
            auto modified = result;

            ++modified.result;

            require_rejected([&]() {
                validate_result_for_task(
                    concurrent,
                    modified
                );
            });
        });

        test("Reject incorrect task ID", [&]() {
            auto modified = result;

            ++modified.task_id;

            require_rejected([&]() {
                validate_result_for_task(
                    concurrent,
                    modified
                );
            });
        });

        test("Reject impossible kernel timing", [&]() {
            auto modified = result;

            modified.gpu_kernel_ns =
                modified.gpu_execution_ns + 1;

            require_rejected([&]() {
                serialize_heterogeneous_result(
                    modified
                );
            });
        });

        test("Reject impossible total timing", [&]() {
            auto modified = result;

            modified.total_execution_ns = 1;

            require_rejected([&]() {
                serialize_heterogeneous_result(
                    modified
                );
            });
        });

        test("Reject missing execution telemetry", [&]() {
            auto modified = result;

            modified.cpu_execution_ns = 0;

            require_rejected([&]() {
                validate_result_for_task(
                    concurrent,
                    modified
                );
            });
        });

        test("Reject malformed result payload", [&]() {
            auto bytes =
                serialize_heterogeneous_result(
                    result
                );

            bytes.push_back(0);

            require_rejected([&]() {
                deserialize_heterogeneous_result(
                    bytes
                );
            });
        });

        std::cout
            << "\n=== PROTOCOL TEST SUMMARY ===\n"
            << "Tests passed: " << passed << '\n'
            << "Protocol version: "
            << HETEROGENEOUS_PROTOCOL_VERSION
            << '\n'
            << "Task payload: "
            << HETEROGENEOUS_TASK_SIZE
            << " bytes\n"
            << "Result payload: "
            << HETEROGENEOUS_RESULT_SIZE
            << " bytes\n"
            << "ALL PROTOCOL TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr
            << "\n[FAIL] "
            << e.what()
            << '\n';

        return 1;
    }
}
