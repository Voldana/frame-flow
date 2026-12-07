#include "core/BoundedQueue.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using ff::BoundedQueue;

TEST(BoundedQueue, KeepsOrder) {
    BoundedQueue<int> queue(3);
    EXPECT_TRUE(queue.push(1));
    EXPECT_TRUE(queue.push(2));
    EXPECT_EQ(queue.pop(), 1);
    EXPECT_EQ(queue.pop(), 2);
}

TEST(BoundedQueue, PushBlocksWhileFull) {
    BoundedQueue<int> queue(1);
    queue.push(1);
    std::atomic<bool> pushed{false};
    std::jthread producer([&] {
        queue.push(2); // Must wait for the consumer: this is the pipeline's backpressure.
        pushed = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(pushed);
    EXPECT_EQ(queue.pop(), 1);
    producer.join();
    EXPECT_TRUE(pushed);
    EXPECT_EQ(queue.pop(), 2);
}

TEST(BoundedQueue, CloseDrainsThenEnds) {
    BoundedQueue<int> queue(4);
    queue.push(7);
    queue.close();
    EXPECT_FALSE(queue.push(8));
    EXPECT_EQ(queue.pop(), 7);
    EXPECT_FALSE(queue.pop().has_value());
}

TEST(BoundedQueue, CloseWakesBlockedThreads) {
    BoundedQueue<int> empty(1);
    BoundedQueue<int> full(1);
    full.push(0);
    std::jthread consumer([&] { EXPECT_FALSE(empty.pop().has_value()); });
    std::jthread producer([&] { EXPECT_FALSE(full.push(1)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    empty.close();
    full.close();
}

TEST(BoundedQueue, ManyProducersAndConsumersLoseNothing) {
    BoundedQueue<int> queue(8);
    constexpr int kPerProducer = 2000;
    std::atomic<long long> sum{0};
    {
        std::vector<std::jthread> consumers;
        for (int c = 0; c < 3; ++c) {
            consumers.emplace_back([&] {
                while (const auto item = queue.pop()) {
                    sum += *item;
                }
            });
        }
        {
            std::vector<std::jthread> producers;
            for (int p = 0; p < 4; ++p) {
                producers.emplace_back([&] {
                    for (int i = 1; i <= kPerProducer; ++i) {
                        queue.push(i);
                    }
                });
            }
        } // Producers joined.
        queue.close();
    } // Consumers joined.
    EXPECT_EQ(sum.load(), 4LL * kPerProducer * (kPerProducer + 1) / 2);
}
