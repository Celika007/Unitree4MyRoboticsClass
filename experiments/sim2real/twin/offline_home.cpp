// Run the installed Z1 controller's BACKTOSTART in memory. No network or SDK client.
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include "FSM/State_BackToStart.h"

class MemoryIO final : public IOInterface {
public:
    MemoryIO() {
        hasGripper = true;
        hasErrorState = false;
        lowCmd = nullptr;
        lowState = nullptr;
    }
    bool sendRecv(const LowlevelCmd*, LowlevelState*) override { return true; }
};

class MemoryPanel final : public CmdPanel {
public:
    MemoryPanel() : CmdPanel({}, EmptyAction(0)) {}
private:
    void _read() override {}
};

int main() {
    // An extra guard in addition to the launcher's private network namespace.
    std::ifstream devices("/proc/net/dev");
    std::string line;
    bool loopback = false;
    while (std::getline(devices, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        if (line.substr(line.find_first_not_of(" \t"), 3) != "lo:") return 10;
        loopback = true;
    }
    if (!loopback) return 10;
    std::array<double, 7> start;
    for (double& q : start) {
        if (!(std::cin >> q) || !std::isfinite(q)) return 1;
    }
    int variant;
    if (!(std::cin >> variant) || variant < 36 || variant > 38) return 1;
    char name[] = "offline";
    char* args[] = {name, nullptr};
    bool running = true;
    CtrlComponents ctrl(1, args);
    ctrl.dt = .004;
    ctrl.armType = variant;
    ctrl.running = &running;
    ctrl.armConfigPath = "../config/";
    ctrl.stateCSV = new CSVTool("../config/savedArmStates.csv");
    ctrl.ioInter = new MemoryIO;
    ctrl.geneObj();
    ctrl.cmdPanel = new MemoryPanel;
    auto* state = ctrl.ioInter->lowState;
    auto* cmd = ctrl.ioInter->lowCmd;
    if (!state || !cmd || !ctrl.hasGripper || state->q.size() != 7 ||
        cmd->q.size() != 7 || ctrl.armType != static_cast<size_t>(variant)) return 2;
    std::copy(start.begin(), start.end(), state->q.begin());
    cmd->q = state->q;
    for (int n = 0; n < 100; ++n) state->runFilter();

    // The vendor trajectory generator uses wall time. Sample every 4 ms and
    // feed the previous reference back as ideal encoder data (no dynamics).
    State_BackToStart home(&ctrl);
    using Clock = std::chrono::steady_clock;
    std::cout << std::setprecision(16);
    auto start_time = Clock::now();
    home.enter();
    for (int i = 0; i < 2500; ++i) {
        std::this_thread::sleep_until(start_time + std::chrono::milliseconds(4*i));
        home.run();
        int next = home.checkChange(static_cast<int>(ArmFSMStateName::INVALID));
        double t = std::chrono::duration<double>(Clock::now() - start_time).count();
        std::cout << "ref " << t << " " << next;
        for (double q : cmd->q) std::cout << " " << q;
        std::cout << '\n';
        if (next == static_cast<int>(ArmFSMStateName::JOINTCTRL)) {
            home.exit();
            return 0;
        }
        if (next != static_cast<int>(ArmFSMStateName::BACKTOSTART)) return 3;
        state->q = cmd->q;
        state->dq = cmd->dq;
        state->runFilter();
    }
    return 4;
}
