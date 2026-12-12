#include "walk_cycle.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

namespace mini_m5 {
namespace {
double SideValue(const nlohmann::json& object, const char* key, std::size_t side) {
    if (!object.contains(key)) return 0.0;
    const auto& value = object.at(key);
    if (value.is_number()) return value.get<double>();
    return value.at(side).get<double>();
}

}  // namespace

double FromHardware(std::size_t joint, double degrees, const Joints& offsets) {
    return kHardwareSign[joint] * degrees * kDegToRad - offsets[joint];
}

std::array<float, kHardwareCount> ToHardware(const Joints& joints, const Joints& offsets) {
    std::array<float, kHardwareCount> raw{};
    for (std::size_t i = 0; i < kJointCount; ++i) {
        raw[kHardwareMap[i]] = static_cast<float>(
            kHardwareSign[i] * (joints[i] + offsets[i]) / kDegToRad);
    }
    return raw;
}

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

Calibration Calibration::Parse(const nlohmann::json& core, const nlohmann::json& offset) {
    Calibration result;
    const auto& jc = core.at("joint_compensation");
    const auto& sc = core.at("shoulder_compensation");
    const double hip_init = jc.value("hip_roll_init_offset", 0.0);
    for (std::size_t side = 0; side < 2; ++side) {
        const std::size_t arm = side * 9;
        const std::size_t leg = arm + 3;
        const bool left = side == 0;
        const char* prefix = left ? "left_" : "right_";
        const auto comp = [&](const char* joint) {
            return jc.value(std::string(prefix) + joint + "_compensation", 0.0);
        };
        const double mirror = left ? 1.0 : -1.0;
        const double shoulder = SideValue(sc, "walking_shoulder_yaw_offset", side);
        const double roll = SideValue(sc, "shoulder_pitch_offset", side);
        const double elbow = jc.value(left ? "shoulder_yaw_offset" : "elbow_yaw_offset", 0.0);
        result.offsets[arm] = -shoulder;
        result.offsets[arm + 1] = mirror * roll;
        result.offsets[arm + 2] = mirror * elbow;
        result.offsets[leg] = mirror * (SideValue(jc, "hip_yaw_offset", side) + comp("hip_yaw"));
        result.offsets[leg + 1] = mirror * (SideValue(jc, "hip_roll_offset", side) + hip_init + comp("hip_roll"));
        result.offsets[leg + 2] = -(jc.value("hip_pitch_offset_degree", 0.0) + comp("hip_pitch"));
        result.offsets[leg + 3] = -comp("knee_pitch");
        result.offsets[leg + 4] = -(SideValue(jc, "ankle_pitch_offset", side) + comp("ankle_pitch"));
        result.offsets[leg + 5] = mirror * (jc.value("ankle_roll_offset", 0.0) + comp("ankle_roll") - comp("hip_roll"));
    }
    for (auto& value : result.offsets) value *= kDegToRad;
    if (offset.contains("offset")) {
        const auto& off = offset.at("offset");
        const auto valid = off.find("gravity_calib_valid");
        if (valid != off.end() && (*valid == true || (valid->is_number_integer() && *valid != 0))) {
            Eigen::Quaterniond fix(off.at("gravity_calib_qw").get<double>(),
                                   off.at("gravity_calib_qx").get<double>(),
                                   off.at("gravity_calib_qy").get<double>(),
                                   off.at("gravity_calib_qz").get<double>());
            const double norm = fix.norm();
            if (!std::isfinite(norm) || norm <= 0.5)
                throw std::runtime_error("invalid gravity calibration quaternion");
            fix.normalize();
            result.gravity_calib_wxyz = std::array<double, 4>{fix.w(), fix.x(), fix.y(), fix.z()};
        }
        result.imu_zero = {offset.at("offset").value("init_roll", 0.0),
                           offset.at("offset").value("init_pitch", 0.0)};
    }
    if (!AllFinite(result.offsets) || !AllFinite(result.imu_zero)) {
        throw std::runtime_error("invalid robot calibration");
    }
    return result;
}

std::optional<std::array<double, 3>> Calibration::CalibratedGravity(
    const std::array<double, 4>& imu_wxyz) const {
    if (!gravity_calib_wxyz) return std::nullopt;
    const auto [w, x, y, z] = imu_wxyz;
    const double norm2 = w*w + x*x + y*y + z*z;
    if (!std::isfinite(norm2) || std::abs(norm2 - 1.0) > 0.02) return std::nullopt;

    // Same body-frame projection and correction direction as l_wbc_ctrl::updateQ.
    const Eigen::Vector3d raw(2*(w*y - z*x), -2*(z*y + w*x), 1 - 2*(w*w + z*z));
    const auto [cw, cx, cy, cz] = *gravity_calib_wxyz;
    const Eigen::Vector3d g = Eigen::Quaterniond(cw, cx, cy, cz) * raw.normalized();
    return std::array<double, 3>{g.x(), g.y(), g.z()};
}

std::array<double, 3> ControllerState::PolicyGravity() const {
    if (gravity_orientation) return *gravity_orientation;
    const double cp = std::cos(rpy[1]);
    return {std::sin(rpy[1]), -cp * std::sin(rpy[0]), -cp * std::cos(rpy[0])};
}

}  // namespace mini_m5

namespace walking {

void TiltShadow::reset() {
    count_ = next_ = 0;
    since_.reset();
    reported_ = false;
    last_tick_.reset();
}

void TiltShadow::observe(Time now, double roll, double pitch, double gx, double gy) {
    if (count_ && (now <= recent(0).time || now - recent(0).time > Ms(20)))
        reset();
    constexpr double to_deg = 57.29577951308232;
    history_[next_] = {now, {std::abs(roll) * to_deg, std::abs(pitch) * to_deg}, std::hypot(gx, gy)};
    next_ = (next_ + 1) % history_.size();
    if (count_ < history_.size()) ++count_;
}

std::optional<TiltShadow::Event> TiltShadow::tick(Time now) {
    const bool continuous = !last_tick_ || (now > *last_tick_ && now - *last_tick_ <= Ms(20));
    last_tick_ = now;
    if (!continuous || !outward(now)) {
        since_.reset();
        reported_ = false;
        return std::nullopt;
    }
    if (!since_) since_ = now;
    if (reported_ || now - *since_ < Ms(30)) return std::nullopt;
    reported_ = true;
    const auto& s = recent(0);
    return Event{now, std::max(s.angle_deg[0], s.angle_deg[1]), s.gyro_xy};
}

const TiltShadow::Sample& TiltShadow::recent(std::size_t age) const {
    return history_[(next_ + history_.size() - 1 - age) % history_.size()];
}

bool TiltShadow::outward(Time now) const {
    if (!count_) return false;
    const auto& s = recent(0);
    const auto axis = s.angle_deg[1] > s.angle_deg[0] ? 1 : 0;
    if (now < s.time || now - s.time > Ms(20) || s.angle_deg[axis] < 25 || s.gyro_xy < 1.5)
        return false;
    for (std::size_t age = 1; age < count_; ++age) {
        const auto& past = recent(age);
        if (now - past.time < Ms(40)) continue;
        const auto span = s.time - past.time;
        return span >= Ms(26) && span <= Ms(54) &&
            s.angle_deg[axis] - past.angle_deg[axis] >= 50 * std::chrono::duration<double>(span).count();
    }
    return false;
}

bool WalkCycle::joints(const std::vector<float>& angles, const std::vector<int16_t>& velocity) {
    if (!mini_m5::ValidHardwareAngles(angles) || velocity.size() < mini_m5::kHardwareCount) return false;
    for (size_t i = 0; i < mini_m5::kJointCount; ++i) {
        const auto hw = mini_m5::kHardwareMap[i];
        state.motors_pos_cur[i] = mini_m5::FromHardware(i, angles[hw], calibration.offsets);
        state.motors_vel_cur[i] = mini_m5::kHardwareSign[i] * velocity[hw] * .087890625 * mini_m5::kDegToRad;
    }
    return true;
}
bool WalkCycle::imu(const std::array<double,3>& rpy, const std::array<double,3>& gyro,
                    const std::array<double,4>& quaternion) {
    if (!mini_m5::AllFinite(rpy) || !mini_m5::AllFinite(gyro)) return false;
    state.rpy = {rpy[0]-calibration.imu_zero[0], rpy[1]-calibration.imu_zero[1], rpy[2]};
    state.baseAngVel = gyro;
    state.gravity_orientation = calibration.CalibratedGravity(quaternion);
    return true;
}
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
