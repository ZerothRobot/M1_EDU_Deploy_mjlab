#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace mini_m5 {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr std::size_t kJointCount = 18;
constexpr std::size_t kHardwareCount = 20;
using Joints = std::array<double, kJointCount>;

// Controller order: left arm, left leg, right arm, right leg.
inline constexpr std::array<std::size_t, kJointCount> kHardwareMap{
    0, 1, 2, 8, 9, 10, 11, 12, 13, 4, 5, 6, 14, 15, 16, 17, 18, 19};
inline constexpr Joints kHardwareSign{
    -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1};

struct ControllerState {
    std::array<double, 3> rpy{};
    std::array<double, 3> baseAngVel{};
    Joints motors_pos_cur{};
    Joints motors_vel_cur{};
    Joints motors_pos_des{};
    std::optional<std::array<double, 3>> gravity_orientation;
    std::array<double, 3> PolicyGravity() const;
};

template <typename Range>
bool AllFinite(const Range& values) {
    for (const auto value : values) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

template <typename Range>
bool ValidHardwareAngles(const Range& degrees) {
    if (degrees.size() < kHardwareCount) return false;
    for (const auto hw : kHardwareMap) {
        // MCU missing-data sentinel is 180.01 degrees; grippers are not controlled.
        if (!std::isfinite(degrees[hw]) || std::fabs(degrees[hw] * kDegToRad) > 3.0) return false;
    }
    return true;
}

double FromHardware(std::size_t joint, double degrees, const Joints& offsets);
std::array<float, kHardwareCount> ToHardware(const Joints& joints, const Joints& offsets);
float ShoulderPitchScale(float vx, float full_speed);

std::filesystem::path ResolvePath(const std::filesystem::path& path,
                                  const std::filesystem::path& base);
struct Calibration {
    Joints offsets{};
    std::array<double, 2> imu_zero{};
    std::optional<std::array<double, 4>> gravity_calib_wxyz;
    std::optional<std::array<double, 3>> CalibratedGravity(
        const std::array<double, 4>& imu_wxyz) const;

    static Calibration Parse(const nlohmann::json& core, const nlohmann::json& offset);
};

// Normalized features in, bounded actor mean out. No observations or motor logic.
class PolicyNetwork {
public:
    virtual ~PolicyNetwork() = default;
    virtual std::array<float, 18> Run(const std::array<float, 63>& input) = 0;
};

std::unique_ptr<PolicyNetwork> LoadCpuNetwork(const std::string& path, int threads);

// Observation history is a training contract, independent of actuator authority.
std::array<bool, 18> ActionFeedbackMask(const nlohmann::json& config);
// Startup only; never called from the control loop.
std::string Sha256File(const std::filesystem::path& path);

}  // namespace mini_m5

// Fixed ONNX actor contract; inference uses ONNX Runtime CPU only.
// gyro(3), gravity(3), q(18), dq(18), last_action(18), command(3).
class OnnxPolicy {
public:
    static constexpr int kObsDim = 63;
    static constexpr int kActionDim = 18;

    OnnxPolicy() = default;

    bool Load(const std::string& config_path);
    void Reset();
    bool ready() const { return ready_; }
    bool entry_complete() const;

    // 50 Hz policy step. Commands are vx and vy in m/s and yaw rate in rad/s.
    bool Step(mini_m5::ControllerState& bus, const std::array<float, 3>& cmd_mps,
              bool hold_entry = false, bool reset_command = false);

    // Interleaved 100 Hz tick: slew the current target without another inference.
    void Tick(mini_m5::ControllerState& bus);

    std::array<float, 3> command_limits() const { return {max_cmd_vx_, max_cmd_vy_, max_cmd_wz_}; }
    float applied_command_vx() const { return obs_[60]; }
    std::uint64_t inference_samples() const { return inference_samples_; }
    float tilt_abort_rad() const { return tilt_abort_rad_; }
    const std::string& load_issue() const { return load_issue_; }

private:
    enum class DeployState {
        kBlend,
        kHome,
        kWalk,
        kSettle,
        kTiltHome,
    };

    // Policy order: left leg, right leg, left arm, right arm.
    static constexpr int kBusMap[kActionDim] = {
        3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 0, 1, 2, 9, 10, 11,
    };

    bool LoadModel(const std::string& model_path, int threads);
    void BuildObs(const mini_m5::ControllerState& bus, const std::array<float, 3>& cmd_mps, bool walking);
    bool Infer();
    void ComputeTarget();                 // target_ = HOME + applied_action_*scale
    void UpdateCommand(mini_m5::ControllerState& bus);
    void ClearActionDelay();
    void ClearActions();
    void TransitionTo(DeployState next, const char* reason);

    bool ready_ = false;
    std::string load_issue_;
    std::array<float, kActionDim> action_scales_{};  // Required from the paired model profile.
    std::array<bool, kActionDim> action_feedback_mask_{};
    float action_clip_ = 4.0f;
    float shoulder_pitch_full_speed_ = 0.0f;
    float shoulder_pitch_raw_limit_ = 4.0f;
    bool shoulder_motion_gate_ = false;
    float hip_phase_arm_deg_ = 0.0f;
    bool hip_phase_arm_yaw_gate_ = true;
    float heading_arm_gain_ = 0.0f;
    bool heading_latched_ = false;
    float heading_target_ = 0.0f;
    float heading_error_ = 0.0f;
    // Right shoulder uses the opposite offset from the left.
    struct HipPhaseArm {
        float Step(float hip, float hip_rate, float vx, float wz, float dt, float limit_deg, bool yaw_gate = true);
        float center_{}, side_{}, age_{}, half_period_{}, envelope_{}, offset_{}, velocity_{}, gate_{};
        int swings_{};
    };
    HipPhaseArm hip_arm_;
    float shoulder_motion_ = 0.0f;
    bool shoulder_command_gate_ = false;  // v317; absent preserves historical scaling.
    float shoulder_stop_rate_ = 0.0f;  // Optional rad/s; old models keep their original behavior.
    float shoulder_scale_factor_ = 1.0f;
    float max_cmd_vx_ = 0.3f;
    float max_cmd_vy_ = 0.0f;
    float max_cmd_wz_ = 0.35f;
    float max_cmd_accel_vx_ = 0.3f;  // m/s^2; normal forward/backward acceleration and braking.
    float policy_dt_ = 0.02f;
    float walk_cmd_threshold_ = 0.02f;
    float cmd_filter_tau_ = 0.0f;
    float cmd_filt_vx_ = 0.0f;
    float tilt_abort_rad_ = 0.7853981634f;  // 45-degree policy tilt stop, shared with the adapter.
    int settle_steps_ = 45;
    int settle_i_ = 0;
    DeployState deploy_state_ = DeployState::kBlend;
    int action_delay_steps_ = 0;
    std::deque<std::array<float, kActionDim>> action_delay_;
    std::array<float, kActionDim> applied_action_{};
    int blend_steps_ = 150;
    int blend_i_ = 0;
    int blend_tick_ = 0;   // Output substeps elapsed.
    bool blend_captured_ = false;
    bool entry_reached_ = false;
    bool blend_done_logged_ = false;
    std::array<float, kActionDim> default_joint_pos_{};
    std::array<float, kActionDim> blend_from_{};
    std::array<float, 3> imu_ang_vel_sign_{1.0f, 1.0f, 1.0f};
    float imu_ang_vel_tau_ = 0.0f;
    std::array<float, 3> imu_ang_vel_filt_{};
    bool imu_filt_inited_ = false;
    // Target slew rate in rad/s.
    float max_velocity_rad_s_ = 5.8f;
    int qdes_substeps_ = 1;
    std::array<float, kActionDim> q_des_prev_{};
    bool q_des_slew_inited_ = false;
    std::array<float, kActionDim> target_{};
    static constexpr int kQdesSmoothTapsMax = 4;
    int qdes_smooth_taps_ = 1;
    int q_des_smooth_i_ = 0;
    std::array<std::array<float, kActionDim>, kQdesSmoothTapsMax> q_des_slew_hist_{};

    std::unique_ptr<mini_m5::PolicyNetwork> network_;
    std::array<float, 63> normalizer_mean_{}, normalizer_std_{};
    float normalizer_eps_ = 0.01f;
    std::uint64_t inference_samples_ = 0;

    std::array<float, kObsDim> obs_{};
    std::array<float, kActionDim> last_action_{};
    std::array<float, kActionDim> previous_action_{};
    bool action_feedback_mean2_ = false;
    std::array<float, kActionDim> action_{};
    int nan_obs_warn_n_ = 0;
};

namespace walking {

using Clock = std::chrono::steady_clock;
using Command = std::array<float, 3>;

// All callers serialize callbacks. A failed sample ends the current session.
class WalkCycle {
public:
    OnnxPolicy policy;
    mini_m5::ControllerState state;
    mini_m5::Calibration calibration;
    bool joints(const std::vector<float>& angles, const std::vector<int16_t>& velocity);
    bool imu(const std::array<double,3>& rpy, const std::array<double,3>& gyro,
             const std::array<double,4>& quaternion);
    void reset();
    bool next(const Command& command);
    bool ready() const { return stable_ticks_ >= 20; }
private:
    bool infer_ = true;
    int stable_ticks_ = 0;
};

class TiltShadow {
    using Time = Clock::time_point;
    using Ms = std::chrono::milliseconds;
    struct Sample {
        Time time{};
        std::array<double, 2> angle_deg{};
        double gyro_xy{};
    };

public:
    struct Event { Time time; double tilt_deg; double gyro_xy; };

    void reset();

    // Inputs are calibrated roll/pitch in radians and body gyro in rad/s.
    void observe(Time now, double roll, double pitch, double gx, double gy);

    std::optional<Event> tick(Time now);

private:
    const Sample& recent(std::size_t age) const;

    bool outward(Time now) const;

    std::array<Sample, 32> history_{};
    std::size_t count_ = 0, next_ = 0;
    std::optional<Time> since_, last_tick_;
    bool reported_ = false;
};

}  // namespace walking
