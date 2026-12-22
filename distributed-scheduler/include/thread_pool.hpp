#pragma once

#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <future>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <stdexcept>
#include <cstddef>

class ThreadPool {
private:
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;

    std::mutex queue_mutex;
    std::condition_variable condition;

    bool stopping = false;

    void worker_loop() {
        while (true) {
            std::function<void()> task;

            {
                std::unique_lock<std::mutex> lock(
                    queue_mutex
                );

                condition.wait(lock, [this] {
                    return stopping || !tasks.empty();
                });

                if (stopping && tasks.empty()) {
                    return;
                }

                task = std::move(tasks.front());
                tasks.pop();
            }

            task();
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(
                queue_mutex
            );

            stopping = true;
        }

        condition.notify_all();

        for (auto& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

public:
    explicit ThreadPool(std::size_t thread_count) {
        if (thread_count == 0) {
            throw std::invalid_argument(
                "Thread count cannot be zero"
            );
        }

        workers.reserve(thread_count);

        try {
            for (std::size_t i = 0;
                 i < thread_count; ++i) {

                workers.emplace_back([this] {
                    worker_loop();
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    template<typename F>
    auto submit(F&& function)
        -> std::future<std::invoke_result_t<F>> {

        using ReturnType = std::invoke_result_t<F>;

        auto task = std::make_shared<
            std::packaged_task<ReturnType()>
        >(std::forward<F>(function));

        auto result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(
                queue_mutex
            );

            if (stopping) {
                throw std::runtime_error(
                    "Cannot submit to stopped pool"
                );
            }

            tasks.emplace([task] {
                (*task)();
            });
        }

        condition.notify_one();

        return result;
    }

    std::size_t size() const {
        return workers.size();
    }

    ~ThreadPool() {
        shutdown();
    }

    ThreadPool(const ThreadPool&) = delete;

    ThreadPool& operator=(const ThreadPool&) = delete;
};
