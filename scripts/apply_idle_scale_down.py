#!/usr/bin/env python3
"""Add idle scale-down and controller timing to an already fit-gated tree.

The latency decrease is unchanged. This patch also lets the server keep
calling the controller while every slot is idle and the live count is above
one, and it decreases after two seconds of that idle state.

This is not the setup path. inference_setup/install_adaptive_server.sh
applies inference_setup/fit-gated-llama-server.patch, which already contains
these edits, to llama.cpp-adaptive/. Do not point this script at llama.cpp/.
"""

from pathlib import Path
import sys

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/pa3/llama.cpp-adaptive")
CONTEXT = ROOT / "tools/server/server-context.cpp"
QUEUE_H = ROOT / "tools/server/server-queue.h"
QUEUE_CPP = ROOT / "tools/server/server-queue.cpp"


def replace_one(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: found {count} occurrences")
    return text.replace(old, new, 1)


def patch_context(text: str) -> str:
    if "decrease_idle" in text and "g_adapt_invocations" in text:
        print("server-context.cpp already patched")
        return text
    text = replace_one(
        text,
        "std::atomic<int> g_parallel_live{1};\n",
        """std::atomic<int> g_parallel_live{1};
std::atomic<uint64_t> g_adapt_invocations{0};
std::atomic<uint64_t> g_adapt_decisions{0};
std::atomic<uint64_t> g_adapt_fit_scans{0};
std::atomic<uint64_t> g_adapt_holds{0};
std::atomic<uint64_t> g_adapt_increases{0};
std::atomic<uint64_t> g_adapt_decreases_performance{0};
std::atomic<uint64_t> g_adapt_decreases_idle{0};
std::atomic<uint64_t> g_adapt_launch_checks{0};
std::atomic<uint64_t> g_adapt_launch_defers{0};
std::atomic<uint64_t> g_adapt_decision_us_sum{0};
std::atomic<uint64_t> g_adapt_decision_us_max{0};
std::atomic<uint64_t> g_adapt_decision_us_median{0};

""",
        "atomics",
    )
    text = replace_one(
        text,
        """std::string adaptive_parallel_metric_line() {
    return std::string("# HELP llamacpp:parallel_live Slots currently allowed to accept work\\n")
        + "# TYPE llamacpp:parallel_live gauge\\n"
        + "llamacpp:parallel_live " + std::to_string(g_parallel_live.load()) + "\\n";
}
""",
        """std::string adaptive_parallel_metric_line() {
    auto line = [&](const char * name, const char * help, uint64_t value) {
        return std::string("# HELP llamacpp:") + name + " " + help + "\\n"
            + "# TYPE llamacpp:" + name + " counter\\n"
            + "llamacpp:" + name + " " + std::to_string(value) + "\\n";
    };
    return std::string("# HELP llamacpp:parallel_live Slots currently allowed to accept work\\n")
        + "# TYPE llamacpp:parallel_live gauge\\n"
        + "llamacpp:parallel_live " + std::to_string(g_parallel_live.load()) + "\\n"
        + line("adapt_invocations", "Calls of the adaptive concurrency controller", g_adapt_invocations.load())
        + line("adapt_decisions", "Controller calls that passed the 500 ms gate", g_adapt_decisions.load())
        + line("adapt_fit_scans", "Deferred requests examined by an increase check", g_adapt_fit_scans.load())
        + line("adapt_holds", "Increase checks refused because no waiting request fit", g_adapt_holds.load())
        + line("adapt_increases", "Successful concurrency increases", g_adapt_increases.load())
        + line("adapt_decreases_performance", "Decreases caused by slow decode", g_adapt_decreases_performance.load())
        + line("adapt_decreases_idle", "Decreases caused by a sustained idle server", g_adapt_decreases_idle.load())
        + line("adapt_launch_checks", "Launch-time KV fit checks", g_adapt_launch_checks.load())
        + line("adapt_launch_defers", "Launch-time fit checks that deferred a request", g_adapt_launch_defers.load())
        + line("adapt_decision_us_sum", "Total microseconds spent in controller decisions", g_adapt_decision_us_sum.load())
        + line("adapt_decision_us_max", "Longest controller decision in microseconds", g_adapt_decision_us_max.load())
        + line("adapt_decision_us_median", "Median controller decision in microseconds", g_adapt_decision_us_median.load());
}
""",
        "metric line",
    )
    if "#include <chrono>" not in text:
        text = replace_one(text, "#include <cmath>\n", "#include <chrono>\n#include <cmath>\n", "chrono")
    text = replace_one(
        text,
        """    // --parallel is the allocated ceiling. n_parallel_live is how many of
    // those slots may accept a new task. Decode latency moves it.
    int n_parallel_live = 1;
    int64_t t_adapt_next_us = 0;
    int64_t t_increase_ready_us = 0;
    int adapt_patience = 0;
    double adapt_base_ms = 0.0;
    bool adapt_have_base = false;
    std::deque<double> adapt_ms_window;
""",
        """    // --parallel is the allocated ceiling. n_parallel_live is how many of
    // those slots may accept a new task. Decode latency and sustained
    // idleness move it. A request that does not fit is not a reason to open
    // another slot.
    int n_parallel_live = 1;
    int64_t t_adapt_next_us = 0;
    int64_t t_increase_ready_us = 0;
    int64_t t_idle_since_us = 0;
    int adapt_patience = 0;
    double adapt_base_ms = 0.0;
    bool adapt_have_base = false;
    std::deque<double> adapt_ms_window;
    std::deque<uint64_t> adapt_decision_us;
""",
        "fields",
    )
    text = replace_one(
        text,
        """        n_parallel_live = 1;
        g_parallel_live.store(n_parallel_live);
        adapt_patience = 0;
        adapt_have_base = false;
        adapt_base_ms = 0.0;
        adapt_ms_window.clear();
        t_adapt_next_us = 0;
        t_increase_ready_us = 0;
""",
        """        n_parallel_live = 1;
        g_parallel_live.store(n_parallel_live);
        adapt_patience = 0;
        adapt_have_base = false;
        adapt_base_ms = 0.0;
        adapt_ms_window.clear();
        adapt_decision_us.clear();
        t_adapt_next_us = 0;
        t_increase_ready_us = 0;
        t_idle_since_us = 0;
        g_adapt_invocations.store(0);
        g_adapt_decisions.store(0);
        g_adapt_fit_scans.store(0);
        g_adapt_holds.store(0);
        g_adapt_increases.store(0);
        g_adapt_decreases_performance.store(0);
        g_adapt_decreases_idle.store(0);
        g_adapt_launch_checks.store(0);
        g_adapt_launch_defers.store(0);
        g_adapt_decision_us_sum.store(0);
        g_adapt_decision_us_max.store(0);
        g_adapt_decision_us_median.store(0);
""",
        "init",
    )
    text = replace_one(
        text,
        """        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
""",
        """        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_poll_while_idle([this]() {
            return n_parallel_live > 1;
        });
""",
        "register poll",
    )
    text = replace_one(
        text,
        """                        if (params_base.kv_unified) {
                            const int need = kv_need_of(task);
                            bool fits = false;
""",
        """                        if (params_base.kv_unified) {
                            g_adapt_launch_checks.fetch_add(1, std::memory_order_relaxed);
                            const int need = kv_need_of(task);
                            bool fits = false;
""",
        "launch check",
    )
    text = replace_one(
        text,
        """                                if (!try_clear_idle_slots()) {
                                    SRV_INF("shared KV defer: need=%d reserved=%d n_ctx=%d id_task=%d\\n",
""",
        """                                if (!try_clear_idle_slots()) {
                                    g_adapt_launch_defers.fetch_add(1, std::memory_order_relaxed);
                                    SRV_INF("shared KV defer: need=%d reserved=%d n_ctx=%d id_task=%d\\n",
""",
        "launch defer",
    )
    text = replace_one(
        text,
        """    void adapt_parallel() {
        const int64_t now = ggml_time_us();
        if (now < t_adapt_next_us) {
            return;
        }
        t_adapt_next_us = now + 500000;
""",
        """    void adapt_parallel() {
        const int64_t now = ggml_time_us();
        g_adapt_invocations.fetch_add(1, std::memory_order_relaxed);
        if (now < t_adapt_next_us) {
            return;
        }
        t_adapt_next_us = now + 500000;
        g_adapt_decisions.fetch_add(1, std::memory_order_relaxed);
        struct adapt_decision_timer {
            std::deque<uint64_t> * samples;
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            ~adapt_decision_timer() {
                const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                samples->push_back(us);
                while (samples->size() > 512) {
                    samples->pop_front();
                }
                std::vector<uint64_t> ordered(samples->begin(), samples->end());
                std::sort(ordered.begin(), ordered.end());
                g_adapt_decision_us_sum.fetch_add(us, std::memory_order_relaxed);
                uint64_t prev = g_adapt_decision_us_max.load(std::memory_order_relaxed);
                while (us > prev && !g_adapt_decision_us_max.compare_exchange_weak(
                    prev, us, std::memory_order_relaxed)) {
                }
                g_adapt_decision_us_median.store(ordered[ordered.size() / 2], std::memory_order_relaxed);
            }
        } adapt_timer{&adapt_decision_us};
""",
        "adapt entry",
    )
    text = replace_one(
        text,
        """            const int need = kv_need_of(task);
            if (!any_waiting || need < fit_need) {
""",
        """            g_adapt_fit_scans.fetch_add(1, std::memory_order_relaxed);
            const int need = kv_need_of(task);
            if (!any_waiting || need < fit_need) {
""",
        "fit scan",
    )
    text = replace_one(
        text,
        """        if (any_waiting && !any_fits && busy >= n_parallel_live && n_parallel_live < ceiling) {
            SRV_INF("adaptive parallel hold: waiting request does not fit need=%d reserved=%d n_ctx=%d\\n",
""",
        """        if (any_waiting && !any_fits && busy >= n_parallel_live && n_parallel_live < ceiling) {
            g_adapt_holds.fetch_add(1, std::memory_order_relaxed);
            SRV_INF("adaptive parallel hold: waiting request does not fit need=%d reserved=%d n_ctx=%d\\n",
""",
        "hold counter",
    )
    text = replace_one(
        text,
        """            SRV_INF("adaptive parallel %d -> %d (%s, deferred=%d, busy=%d, ms=%.2f, base=%.2f, n=%zu)\\n",
                    n_parallel_live, next, reason, deferred, busy, median, adapt_base_ms, adapt_ms_window.size());
            n_parallel_live = next;
""",
        """            SRV_INF("adaptive parallel %d -> %d (%s, deferred=%d, busy=%d, ms=%.2f, base=%.2f, n=%zu)\\n",
                    n_parallel_live, next, reason, deferred, busy, median, adapt_base_ms, adapt_ms_window.size());
            if (std::strcmp(reason, "increase") == 0) {
                g_adapt_increases.fetch_add(1, std::memory_order_relaxed);
            } else if (std::strcmp(reason, "decrease_performance") == 0) {
                g_adapt_decreases_performance.fetch_add(1, std::memory_order_relaxed);
            } else if (std::strcmp(reason, "decrease_idle") == 0) {
                g_adapt_decreases_idle.fetch_add(1, std::memory_order_relaxed);
            }
            n_parallel_live = next;
""",
        "commit counters",
    )
    text = replace_one(
        text,
        """        if (degraded && n_parallel_live > 1) {
            int reduced = (int) std::ceil(n_parallel_live * 0.5 - 1e-12);
            if (reduced >= n_parallel_live) {
                reduced = n_parallel_live - 1;
            }
            commit(std::max(1, reduced), "decrease_performance");
            return;
        }
""",
        """        if (degraded && n_parallel_live > 1) {
            int reduced = (int) std::ceil(n_parallel_live * 0.5 - 1e-12);
            if (reduced >= n_parallel_live) {
                reduced = n_parallel_live - 1;
            }
            commit(std::max(1, reduced), "decrease_performance");
            return;
        }
        // A drop in arrivals makes decode faster, so the latency rule above
        // cannot see it. Two seconds with nothing running and nothing waiting
        // is the observation. The same halving and cooldown apply.
        const bool idle = busy == 0 && !any_waiting;
        if (!idle) {
            t_idle_since_us = 0;
        } else if (n_parallel_live > 1) {
            if (t_idle_since_us == 0) {
                t_idle_since_us = now;
            }
            if (now - t_idle_since_us >= 2000000 && now >= t_increase_ready_us) {
                int reduced = (int) std::ceil(n_parallel_live * 0.5 - 1e-12);
                if (reduced >= n_parallel_live) {
                    reduced = n_parallel_live - 1;
                }
                t_idle_since_us = 0;
                commit(std::max(1, reduced), "decrease_idle");
                return;
            }
        }
""",
        "idle decrease",
    )
    return text


def patch_queue_h(text: str) -> str:
    if "on_poll_while_idle" in text:
        print("server-queue.h already patched")
        return text
    text = replace_one(
        text,
        "    std::function<void(void)>                 callback_update_slots;\n",
        "    std::function<void(void)>                 callback_update_slots;\n"
        "    std::function<bool()>                     callback_poll_while_idle;\n",
        "poll field",
    )
    text = replace_one(
        text,
        """    void on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }
""",
        """    void on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }

    // While this returns true and the queue is idle, start_loop wakes every
    // 500 ms so the controller can observe the idle interval. The callback
    // must not take mutex_tasks.
    void on_poll_while_idle(std::function<bool()> callback) {
        callback_poll_while_idle = std::move(callback);
    }
""",
        "poll setter",
    )
    return text


def patch_queue_cpp(text: str) -> str:
    if "callback_poll_while_idle &&" in text:
        print("server-queue.cpp already patched")
        return text
    text = replace_one(
        text,
        """            } else {
                // wait for new tasks or timeout for checking sleeping condition
                bool res = condition_tasks.wait_for(lock, max_wait_time, [&]{
                    return (!queue_tasks.empty() || !running);
                });
                if (res) {
                    break; // new task arrived or terminate
                }
                // otherwise, loop again to check sleeping condition
            }
""",
        """            } else {
                // An idle server otherwise blocks here until the next request,
                // so a controller that needs to watch an idle interval never
                // runs. Poll only while the callback asks for it.
                const bool poll = callback_poll_while_idle && callback_poll_while_idle();
                const auto slice = poll ? std::chrono::milliseconds(500) : max_wait_time;
                bool res = condition_tasks.wait_for(lock, slice, [&]{
                    return (!queue_tasks.empty() || !running);
                });
                if (res) {
                    break; // new task arrived or terminate
                }
                if (poll) {
                    break; // update_slots, so the controller observes this idle interval
                }
            }
""",
        "idle poll wait",
    )
    return text


def main() -> None:
    for path, patcher in (
        (CONTEXT, patch_context),
        (QUEUE_H, patch_queue_h),
        (QUEUE_CPP, patch_queue_cpp),
    ):
        original = path.read_text()
        backup = path.with_suffix(path.suffix + ".bak-before-idle")
        if not backup.exists():
            backup.write_text(original)
            print("backup", backup)
        updated = patcher(original)
        if updated != original:
            path.write_text(updated)
            print("patched", path)
        else:
            print("unchanged", path)


if __name__ == "__main__":
    main()
