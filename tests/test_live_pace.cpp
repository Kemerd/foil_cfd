/**
 * @file test_live_pace.cpp
 * @brief The live tool's pace account (docs/LIVE.md, "Pace";
 *        live_frames.h PaceClock): simulated time earned against real time,
 *        whole steps only, no burst after a stall, garbage held off.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_live_pace
 *
 * Checks:
 *   1. At pace x the account earns x simulated seconds per real second, in
 *      whole steps: 1/1000 of a 6000 rpm rotor's 1e-4 s steps is one step
 *      every 0.1 s; over ten real seconds the steps taken sum to 10 x pace
 *      within one step.
 *   2. A stall of a minute owes at most catchUpS of pace plus one step.
 *   3. untilStep says how long the next step waits, and 0 once it is due.
 *   4. reset() starts the account over; a clock that went back earns nothing;
 *      a pace or step that is not a positive number earns nothing.
 *
 * CPU only.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "live_frames.h"

namespace {

int g_failures = 0;

/// @brief Report one check; failures are counted, the run continues.
void expect(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

}  // namespace

int main() {
    using foilcfd::live::PaceClock;
    std::printf("test_live_pace\n");
    const double dt = 1e-4;  // a lattice step [s]

    // ---- 1. the rate: simulated seconds per real second, whole steps ----
    {
        PaceClock p;
        p.reset(0.0);
        const double pace = 1e-3;
        std::int64_t taken = 0;
        std::int64_t firstAt = -1;  // the 20 ms tick the first step came at
        for (int tick = 1; tick <= 500; ++tick) {  // 10 s of 20 ms ticks
            const std::int64_t e = p.earn(tick * 0.02, pace, dt, 0.25);
            if (e > 0 && firstAt < 0) firstAt = tick;
            p.spend(e, dt);
            taken += e;
        }
        expect(std::llabs(taken - 100) <= 1, "1/1000 of real time: 100 steps of 0.1 ms in 10 s (" + std::to_string(taken) + ")");
        expect(firstAt == 5, "the first step is earned after 0.1 s (tick " + std::to_string(firstAt) + ")");
        PaceClock q;
        q.reset(0.0);
        std::int64_t fast = 0;
        for (int tick = 1; tick <= 50; ++tick) {
            const std::int64_t e = q.earn(tick * 0.02, 0.5, dt, 0.25);
            q.spend(e, dt);
            fast += e;
        }
        expect(std::llabs(fast - 5000) <= 1, "half of real time: 5000 steps in 1 s (" + std::to_string(fast) + ")");
    }

    // ---- 2. no burst after a stall ----
    {
        PaceClock p;
        p.reset(0.0);
        const std::int64_t e = p.earn(60.0, 0.1, dt, 0.25);
        expect(e <= static_cast<std::int64_t>(std::floor((0.1 * 0.25 + dt) / dt)), "a minute's stall owes a quarter second of pace at most (" + std::to_string(e) + " steps)");
    }

    // ---- 3. the wait for the next step ----
    {
        PaceClock p;
        p.reset(0.0);
        expect(p.earn(0.0, 1e-3, dt, 0.25) == 0, "nothing is earned at once");
        expect(std::fabs(p.untilStep(1e-3, dt) - 0.1) < 1e-9, "the first step waits 0.1 s at 1/1000");
        p.earn(0.1, 1e-3, dt, 0.25);
        expect(p.untilStep(1e-3, dt) < 1e-9, "and is due after it");
    }

    // ---- 4. resets and garbage ----
    {
        PaceClock p;
        p.reset(0.0);
        p.earn(1.0, 1.0, dt, 0.25);
        p.reset(5.0);
        expect(p.owed == 0.0, "reset empties the account");
        expect(p.earn(4.0, 1.0, dt, 0.25) == 0, "a clock that went back earns nothing");
        expect(p.earn(6.0, 0.0, dt, 0.25) == 0 && p.earn(6.0, NAN, dt, 0.25) == 0, "a pace that is not positive earns nothing");
        expect(p.earn(6.0, 1.0, 0.0, 0.25) == 0, "a step that is not positive earns nothing");
        expect(p.untilStep(0.0, dt) == 0.0 && p.untilStep(1.0, -1.0) == 0.0, "untilStep of garbage is 0");
    }

    std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "passed", g_failures);
    return g_failures ? 1 : 0;
}
