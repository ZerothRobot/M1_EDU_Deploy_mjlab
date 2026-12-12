"""Run production Handoff methods with a deterministic clock and publisher spies."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

src=Path(sys.argv[1]).read_text().split('class Handoff final',1)[1]
def method(name):
    m=re.search(r'(?m)^    (?:bool|void) '+name+r'\([^\n]*\)[^\n]*\{',src)
    if not m:
        raise AssertionError(f'missing Handoff::{name}')
    depth=1
    end=m.end()
    while depth:
        depth+=(src[end]=='{')-(src[end]=='}')
        end+=1
    return src[m.start():end]

constants=re.search(r'(?ms)^    enum class Phase .*?(?=^\s*bool recoveryInProgress)',src)[0]
methods=('recoveryInProgress','imuFresh','disabled','recoveryGait','torqueOff','fault',
         'primaryTorque','feedback','sendGetUp','owned','baseline','lease','safe',
         'requestMode','requestHold','setHold','beginSettle','finishExit','acknowledge',
         'joy','candidate','tick')
body=r'''
#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <vector>
#define RCLCPP_ERROR(logger, format, reason) ((void)(reason))
using namespace std::chrono_literals;
struct Clock {
    using time_point = std::chrono::steady_clock::time_point;
    inline static time_point time{1s};
    static time_point now() { return time; }
};
constexpr auto kKpPending = "/nonexistent-m1-test-guard";
struct Motion { int control_mode, gait_type, var_reserve_1{}; };
struct Torque { std::vector<uint8_t> data; };
struct Angles {
    struct Layout { struct Dim { std::string label; }; std::vector<Dim> dim; } layout;
    std::vector<float> data;
};
struct Bool { bool data; };
struct Joy { std::vector<float> axes; std::vector<int> buttons; };
struct Mode { uint8_t data; };
struct Lease { uint64_t data; };
template <class M> struct Pub {
    std::vector<M> log;
    void publish(const M& m){ log.push_back(m); }
};
struct Handoff {
CONSTANTS
    Phase phase_=Phase::Walking;
    uint64_t token_=1234;
    Clock::time_point last_state_=Clock::now(), available_=Clock::now(), last_request_=Clock::now(), last_target_=Clock::now();
    Clock::time_point imu_at_=Clock::now(), settle_since_{}, settle_stable_{};
    Clock::time_point off_at_{}, mode_at_{}, getup_at_{}, recovery_at_{}, fault_at_{};
    double roll_=0, pitch_=0, gyro_x_=0, gyro_y_=0;
    bool active_=false, vehicle_=false, safe_=true, walk_held_=false, exit_held_=false;
    bool disabled_state_=false, getup_held_=false, recovery_enabled_=false;
    std::optional<Torque> staged_enable_;
    std::mt19937_64 random_{7};
    Pub<Torque> torque_data; Pub<Lease> lease_data; Pub<Mode> mode_data;
    Pub<Angles> angle_data; Pub<Joy> joy_data; Pub<Bool> hold_data, base_data;
    Pub<Torque>* torque_=&torque_data; Pub<Lease>* lease_=&lease_data;
    Pub<Mode>* mode_request_=&mode_data; Pub<Angles>* selected_=&angle_data;
    Pub<Joy>* primary_joy_=&joy_data; Pub<Bool>* hold_=&hold_data; Pub<Bool>* base_=&base_data;
    bool wiringReady() const { return true; }
METHODS
};
using Phase=Handoff::Phase;
Joy buttons(std::initializer_list<int> values={}) {
    Joy j{std::vector<float>(8,0),std::vector<int>(11,0)};
    for(auto button:values) j.buttons.at(button)=1;
    return j;
}
Angles candidate(uint64_t token) {
    auto t=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    return {{{{std::to_string(token)+":"+std::to_string(t)}}},std::vector<float>(20,0)};
}
void advance(Handoff& h, std::chrono::milliseconds dt, bool imu=true) {
    Clock::time+=dt;
    if(imu) h.imu_at_=Clock::now();
}
void expectFault(const Handoff& h){
    assert(h.phase_==Phase::FaultLatched && h.token_==0);
    assert(h.lease_data.log.back().data==0);
    assert((h.torque_data.log.back().data==std::vector<uint8_t>{0,0}));
    assert(std::none_of(h.mode_data.log.begin(),h.mode_data.log.end(),[](auto msg){return msg.data==2;}));
}
void requestRecovery(Handoff& h) {
    h.feedback({0,53}); expectFault(h);
    h.acknowledge(true);
    advance(h,30ms); h.feedback({0,53});
    h.joy(buttons({4,7}));
    assert(h.phase_==Phase::RecoveryPending);
}
int main() {
    for(bool settling : {false,true}){
        Handoff h;
        if(settling) h.beginSettle();
        h.candidate(candidate(h.token_));
        assert(h.angle_data.log.size()==1);
        advance(h,151ms);
        h.tick(); expectFault(h);
        h.candidate(candidate(1234));
        h.primaryTorque({{1,255}});
        assert(h.angle_data.log.size()==1 && h.torque_data.log.size()==1);
    }
    {
        Handoff h; h.joy(buttons({0})); expectFault(h);
        h.acknowledge(true);
        h.joy(buttons({4,7})); assert(h.phase_==Phase::FaultLatched);
        advance(h,30ms); h.feedback({0,53});
        h.joy(buttons({4,7})); assert(h.phase_==Phase::FaultLatched);
        h.joy(buttons());
        h.joy(buttons({4,7})); assert(h.phase_==Phase::RecoveryPending);
        assert(h.joy_data.log.size()==1 && h.joy_data.log.front().buttons[7]==1);
        h.primaryTorque({{1,255}}); assert(h.torque_data.log.size()==1);
        h.feedback({0,29}); assert(h.phase_==Phase::Recovering && h.recovery_enabled_);
        assert(h.torque_data.log.size()==2 && h.torque_data.log.back().data.front()==1);
        h.candidate(candidate(1234)); assert(h.angle_data.log.empty());
        h.feedback({0,52}); h.feedback({0,15}); h.feedback({1,0});
        assert(h.phase_==Phase::Idle && h.token_==0 && !h.hold_data.log.back().data);
    }
    {
        Handoff h; requestRecovery(h);
        // Stock feedback may report limbs reset while torque still describes disabled mode.
        h.feedback({0,29});
        h.primaryTorque({{0,15}});
        assert(h.phase_==Phase::Recovering && !h.recovery_enabled_);
        assert(h.torque_data.log.size()==1 && (h.torque_data.log.back().data==std::vector<uint8_t>{0,0}));
        h.primaryTorque({{1,255}});
        assert(h.recovery_enabled_ && (h.torque_data.log.back().data==std::vector<uint8_t>{1,255}));
        h.feedback({0,52}); h.feedback({0,10}); h.feedback({1,0});
        assert(h.phase_==Phase::Idle && h.token_==0 && !h.hold_data.log.back().data);
    }
    {
        Handoff h; requestRecovery(h);
        h.feedback({0,29}); h.primaryTorque({{1,255}});
        assert(h.recovery_enabled_);
        h.primaryTorque({{0,15}}); expectFault(h);
        const auto count=h.torque_data.log.size();
        h.primaryTorque({{1,255}});
        assert(h.torque_data.log.size()==count);
    }
    {
        Handoff h; requestRecovery(h);
        h.primaryTorque({{1,255}}); h.primaryTorque({{0,15}});
        h.feedback({0,29});
        assert(!h.recovery_enabled_ && h.torque_data.log.size()==1);
        advance(h,201ms,false);
        h.primaryTorque({{1,255}}); expectFault(h);
        assert(std::all_of(h.torque_data.log.begin(),h.torque_data.log.end(),[](auto msg){return msg.data.front()==0;}));
    }
    {
        Handoff h; requestRecovery(h);
        h.feedback({0,29}); h.primaryTorque({{0,15}});
        for(int i=0;i<10;++i){ advance(h,200ms); h.feedback({0,29}); h.tick(); }
        expectFault(h);
        assert(std::all_of(h.torque_data.log.begin(),h.torque_data.log.end(),[](auto msg){return msg.data.front()==0;}));
    }
    {
        Handoff h; h.joy(buttons({0})); h.acknowledge(true);
        advance(h,30ms); h.feedback({0,53});
        h.joy(buttons({4,7})); assert(h.phase_==Phase::RecoveryPending);
        h.primaryTorque({{1,255}});
        for(int i=0;i<11;++i){ advance(h,200ms); h.feedback({0,53}); h.tick(); }
        expectFault(h);
        assert(std::all_of(h.torque_data.log.begin(),h.torque_data.log.end(),[](auto msg){return msg.data.front()==0;}));
    }
    {
        Handoff h; h.beginSettle();
        for(int i=0;i<130;++i) {
            advance(h,20ms); h.feedback({1,0}); h.candidate(candidate(1234)); h.tick();
        }
        assert(h.phase_==Phase::Returning && h.token_==0 && h.mode_data.log.back().data==2);
        assert(h.torque_data.log.empty());
        h.acknowledge(true); assert(h.phase_==Phase::Idle);
    }
    {
        Handoff h; advance(h,151ms);
        h.candidate(candidate(1234)); expectFault(h);
        assert(h.angle_data.log.empty());
    }
    {
        Handoff h; h.feedback({0,53}); expectFault(h);
    }
    {
        Handoff h; advance(h,201ms,false);
        h.tick(); expectFault(h);
    }
    std::cout << "PASS: fall and feedback loss, normal settle, recovery message order, timeout and abort\n";
}
'''
with tempfile.TemporaryDirectory() as out:
    code=Path(out)/'handoff.cpp'
    exe=Path(out)/'handoff'
    code.write_text(body.replace('CONSTANTS',constants).replace('METHODS','\n'.join(map(method,methods))))
    subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror',str(code),'-o',str(exe)],check=True)
    subprocess.run([exe],check=True)
