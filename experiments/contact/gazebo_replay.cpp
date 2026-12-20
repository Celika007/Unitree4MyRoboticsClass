// Replay joint references in Gazebo Classic ODE and report the free T pose.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    if (std::string(argv[1]) == "--convert") {
        auto description = sdf::readFile(argv[2]);
        if (!description) return 8;
        std::cout << description->ToString();
        return 0;
    }
    if (!gazebo::setupServer()) return 9;
    auto world = gazebo::loadWorld(argv[1]);
    if (!world) return 3;
    auto robot = world->ModelByName("z1_description");
    auto tee = world->ModelByName("tee");
    if (!robot || !tee) return 4;
    std::array<gazebo::physics::JointPtr, 7> joints;
    for (int i = 0; i < 7; ++i) {
        joints[i] = robot->GetJoint(i == 6 ? "jointGripper" : "joint" + std::to_string(i + 1));
        if (!joints[i]) return 5;
    }
    std::ifstream commands(argv[2]);
    std::array<double, 7> q;
    for (int i = 0; i < 7; ++i) {
        if (!(commands >> q[i])) return 6;
        joints[i]->SetPosition(0, q[i]);
    }
    for (int tick = 0; commands >> q[0]; ++tick) {
        for (int i = 1; i < 7; ++i) if (!(commands >> q[i])) return 7;
        for (int step = 0; step < 10; ++step) {
            for (int i = 0; i < 7; ++i) {
                double limit = i == 6 ? 4 : (i == 1 ? 60 : 30);
                double torque = (i == 6 ? 18 : 210) * (q[i] - joints[i]->Position(0))
                                - (i == 6 ? 1.3 : 12) * joints[i]->GetVelocity(0);
                joints[i]->SetForce(0, std::clamp(torque, -limit, limit));
            }
            world->Step(1);
        }
    }
    auto p = tee->WorldPose();
    std::cout << std::setprecision(12) << "TEE " << p.Pos().X() << " " << p.Pos().Y() << " "
              << p.Pos().Z() << " " << p.Rot().Roll() << " " << p.Rot().Pitch() << " " << p.Rot().Yaw() << "\n";
    gazebo::shutdown();
}
catch (const gazebo::common::Exception& error) {
    std::cerr << error.GetErrorStr() << "\n";
    return 10;
}
