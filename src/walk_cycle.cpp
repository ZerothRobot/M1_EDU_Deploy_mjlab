#include "walk_cycle.h"

#include "m1_policy.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace mini_m5 {

std::filesystem::path ResolvePath(const std::filesystem::path& path,
                                  const std::filesystem::path& base) {
    if (path.empty()) throw std::invalid_argument("empty configuration/model path");
    return std::filesystem::absolute(path.is_absolute() ? path : base / path).lexically_normal();
}

float ShoulderPitchScale(float vx, float full_speed) {
    if (full_speed <= 0.0f) return 1.0f;
    const float speed = std::clamp(std::fabs(vx) / full_speed, 0.0f, 1.0f);
    return speed * speed * (3.0f - 2.0f * speed);
}

}  // namespace mini_m5

namespace walking {

void WalkCycle::reset() {
    policy.Reset();
    infer_ = true;
    stable_ticks_ = 0;
}
bool WalkCycle::next(const Command& command) {
    const double tilt = std::max(std::abs(state.rpy[0]),std::abs(state.rpy[1]));
    if (tilt > policy.tilt_abort_rad()) return false;
    if (infer_) {
        if (!policy.Step(state, ready() ? command : Command{}, !ready())) return false;
    } else {
        policy.Tick(state);
    }
    infer_ = !infer_;
    if (!mini_m5::AllFinite(state.motors_pos_des)) return false;
    if (!ready()) {
        bool settled = policy.entry_complete() && tilt <= .4;
        for (double v : state.baseAngVel) settled &= std::abs(v) <= .30;
        for (size_t i=0;i<mini_m5::kJointCount;++i)
            settled &= std::abs(state.motors_pos_cur[i]-state.motors_pos_des[i]) <= .10;
        stable_ticks_ = settled ? stable_ticks_+1 : 0;
    }
    return true;
}
}  // namespace walking


struct m1_policy {
    walking::WalkCycle cycle;
    bool failed = false;
    // Session gyro bias in rad/s. A valid sidecar file wins; otherwise the
    // entry stance may estimate it. Zero leaves the host gyro unchanged.
    std::array<double, 3> gyro_bias{};
    bool gyro_bias_from_file = false;
    bool gyro_bias_locked = false;
    int gyro_still_samples = 0;
    std::array<double, 3> gyro_still_sum{};
};

namespace {

constexpr int kGyroBiasSamples = 100;  // 1 s at the 10 ms step rate.
constexpr double kGyroBiasEstimateLimit = 0.05;
constexpr double kGyroBiasFileLimit = 0.2;
constexpr double kStillTiltRad = 0.4;
constexpr double kStillJointVel = 0.5;
constexpr double kStillGyroRadS = 0.5;

bool LoadGyroBiasFile(m1_policy* instance, const char* profile) {
    const auto path = std::filesystem::path(profile).parent_path() / "imu_gyro_bias.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    try {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("unreadable");
        const auto value = nlohmann::json::parse(in).at("gyro_bias_rad_s");
        if (!value.is_array() || value.size() != 3) throw std::runtime_error("need 3 values");
        std::array<double, 3> bias{};
        for (int k = 0; k < 3; ++k) {
            bias[k] = value.at(k).get<double>();
            if (!std::isfinite(bias[k]) || std::abs(bias[k]) > kGyroBiasFileLimit)
                throw std::runtime_error("out of range");
        }
        instance->gyro_bias = bias;
        instance->gyro_bias_from_file = true;
        instance->gyro_bias_locked = true;
        std::cerr << "[MiniM5] gyro bias file " << path.string() << " rad/s "
                  << bias[0] << " " << bias[1] << " " << bias[2] << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[MiniM5] ignore gyro bias file " << path.string() << ": " << e.what() << std::endl;
        return false;
    }
}

bool GyroStill(const m1_policy_input* input) {
    const double tilt = std::max(std::abs(input->roll_pitch_yaw_rad[0]), std::abs(input->roll_pitch_yaw_rad[1]));
    if (tilt > kStillTiltRad) return false;
    for (double velocity : input->velocity_rad_s)
        if (std::abs(velocity) > kStillJointVel) return false;
    for (double gyro : input->body_gyro_rad_s)
        if (std::abs(gyro) > kStillGyroRadS) return false;
    return true;
}

void LockGyroBias(m1_policy* instance, const std::array<double, 3>& bias, const char* reason) {
    instance->gyro_bias = bias;
    instance->gyro_bias_locked = true;
    instance->gyro_still_samples = 0;
    instance->gyro_still_sum.fill(0.0);
    std::cerr << "[MiniM5] gyro bias " << reason << " rad/s " << bias[0] << " " << bias[1] << " "
              << bias[2] << std::endl;
}

void UpdateGyroBias(m1_policy* instance, const m1_policy_input* input) {
    if (instance->gyro_bias_locked) return;
    if (instance->cycle.ready()) {
        LockGyroBias(instance, {}, "unchanged");
        return;
    }
    if (!GyroStill(input)) {
        instance->gyro_still_samples = 0;
        instance->gyro_still_sum.fill(0.0);
        return;
    }
    for (int k = 0; k < 3; ++k) instance->gyro_still_sum[k] += input->body_gyro_rad_s[k];
    if (++instance->gyro_still_samples < kGyroBiasSamples) return;
    std::array<double, 3> mean{};
    bool accepted = true;
    for (int k = 0; k < 3; ++k) {
        mean[k] = instance->gyro_still_sum[k] / static_cast<double>(kGyroBiasSamples);
        accepted = accepted && std::isfinite(mean[k]) && std::abs(mean[k]) <= kGyroBiasEstimateLimit;
    }
    LockGyroBias(instance, accepted ? mean : std::array<double, 3>{}, accepted ? "estimated" : "unchanged");
}

void ClearEstimatedGyroBias(m1_policy* instance) {
    instance->gyro_still_samples = 0;
    instance->gyro_still_sum.fill(0.0);
    if (instance->gyro_bias_from_file) return;
    instance->gyro_bias.fill(0.0);
    instance->gyro_bias_locked = false;
}

}  // namespace

extern "C" m1_policy *m1_policy_create(uint32_t version, uint32_t input_bytes, const char *profile) {
    if (!profile || version != M1_POLICY_ABI_VERSION || input_bytes != sizeof(m1_policy_input))
        return nullptr;
    try {
        auto instance = std::make_unique<m1_policy>();
        if (!instance->cycle.policy.Load(profile)) return nullptr;
        LoadGyroBiasFile(instance.get(), profile);
        instance->cycle.reset();
        return instance.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void m1_policy_reset(m1_policy *instance) {
    if (instance) {
        instance->cycle.reset();
        ClearEstimatedGyroBias(instance);
        instance->failed = false;
    }
}

extern "C" int m1_policy_step(m1_policy *instance, const m1_policy_input *input, double *target) {
    if (!instance || instance->failed) return M1_POLICY_ERROR;
    instance->failed = true;
    if (!input || !target) return M1_POLICY_ERROR;
    using mini_m5::AllFinite;
    if (!AllFinite(input->position_rad) || !AllFinite(input->velocity_rad_s) ||
        !AllFinite(input->roll_pitch_yaw_rad) || !AllFinite(input->body_gyro_rad_s) ||
        !AllFinite(input->body_gravity) || !AllFinite(input->command)) return M1_POLICY_ERROR;
    const double norm = std::hypot(input->body_gravity[0], input->body_gravity[1], input->body_gravity[2]);
    if (std::abs(norm - 1.) > 0.02) return M1_POLICY_ERROR;
    try {
        auto& cycle = instance->cycle;
        auto& state = cycle.state;
        std::copy_n(input->position_rad, 18, state.motors_pos_cur.begin());
        std::copy_n(input->velocity_rad_s, 18, state.motors_vel_cur.begin());
        std::copy_n(input->roll_pitch_yaw_rad, 3, state.rpy.begin());
        std::copy_n(input->body_gyro_rad_s, 3, state.baseAngVel.begin());
        UpdateGyroBias(instance, input);
        for (int k = 0; k < 3; ++k) state.baseAngVel[k] -= instance->gyro_bias[k];
        std::copy_n(input->body_gravity, 3, state.projected_gravity.begin());
        walking::Command command{};
        std::copy_n(input->command, command.size(), command.begin());
        if (!cycle.next(command)) return M1_POLICY_ERROR;
        std::copy(state.motors_pos_des.begin(), state.motors_pos_des.end(), target);
        instance->failed = false;
        return cycle.ready() ? M1_POLICY_WALKING : M1_POLICY_ENTERING;
    } catch (...) {
        return M1_POLICY_ERROR;
    }
}

extern "C" void m1_policy_destroy(m1_policy *instance) {
    delete instance;
}
