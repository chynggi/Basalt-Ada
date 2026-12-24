// Load watchdog only. Planners and the serving RAM guard always use the current commit limit.
#pragma once

#include <cstdint>

namespace basalt::platform {

// At the 100 ms polling interval allow up to two seconds for Windows to grow the page file.
// Never defer physical pressure or a nearly exhausted commit limit.
class CommitRetry {
    unsigned polls_ = 0;

public:
    bool defer(uint64_t physical, uint64_t commit, uint64_t floor) {
        if (physical < floor || commit >= floor || commit <= floor / 4) {
            polls_ = 0;
            return false;
        }
        if (polls_ == 20) return false;
        ++polls_;
        return true;
    }
};

}  // namespace basalt::platform
