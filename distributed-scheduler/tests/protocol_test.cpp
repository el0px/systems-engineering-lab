#include "protocol.hpp"
#include <cassert>
#include <iostream>

int main() {
    Task original{
        1,
        TaskType::SUM_RANGE,
        1,
        1000000
    };

    auto buffer = serialize_task(original);
    auto decoded = deserialize_task(buffer);

    assert(buffer.size() == 28);
    assert(original.id == decoded.id);
    assert(original.type == decoded.type);
    assert(original.start == decoded.start);
    assert(original.end == decoded.end);

    std::cout << "Protocol test passed\n";

    return 0;
}
