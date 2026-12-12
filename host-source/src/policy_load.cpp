#include "walk_cycle.h"
#include "build_version.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <openssl/evp.h>

namespace mini_m5 {
std::array<bool, 18> ActionFeedbackMask(const nlohmann::json& config) {
    std::array<bool, 18> mask{};
    if (config.contains("action_feedback_mask")) {
        const auto& indices = config.at("action_feedback_mask");
        if (!indices.is_array()) throw std::runtime_error("action_feedback_mask must be an array");
        for (const auto& value : indices) {
            if (!value.is_number_integer()) throw std::runtime_error("invalid feedback mask index");
            const int index = value.get<int>();
            if (index < 0 || index >= 18 || mask[index]) throw std::runtime_error("invalid or duplicate feedback mask index");
            mask[index] = true;
        }
    } else {
        // Historical normalizers identify channels that were always zero.
        const auto& mean = config.at("obs_normalizer_mean");
        const auto& std = config.at("obs_normalizer_std");
        if (mean.size() != 63 || std.size() != 63) throw std::runtime_error("invalid feedback normalizer");
        for (std::size_t k = 0; k < mask.size(); ++k)
            mask[k] = mean.at(42 + k).get<float>() == 0.0f && std.at(42 + k).get<float>() == 0.0f;
    }
    return mask;
}
namespace {
std::string Digest(const nlohmann::json& object, const char* key) {
    const auto value = object.at(key).get<std::string>();
    if (value.size() != 64 || value.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error(std::string("invalid SHA256: ") + key);
    return value;
}
}
std::string Sha256File(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot hash file: " + path.string());
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("SHA256 initialization failed");
    std::array<char, 65536> buffer{};
    while (file.read(buffer.data(), buffer.size()) || file.gcount() > 0)
        if (EVP_DigestUpdate(ctx.get(), buffer.data(), static_cast<std::size_t>(file.gcount())) != 1)
            throw std::runtime_error("SHA256 update failed");
    if (file.bad() || !file.eof()) throw std::runtime_error("cannot read input for SHA256");
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest.data(), &length) != 1 || length != 32)
        throw std::runtime_error("SHA256 finalization failed");
    std::ostringstream result;
    for (unsigned int i = 0; i < length; ++i)
        result << std::hex << std::setfill('0') << std::setw(2) << static_cast<unsigned>(digest[i]);
    return result.str();
}

namespace {
std::filesystem::path VerifyPolicyArtifacts(const std::filesystem::path& config_path,
                                            const nlohmann::json& config) {
    const auto path = std::filesystem::absolute(config_path).lexically_normal();
    if (std::filesystem::exists(path.parent_path() / ".installing"))
        throw std::runtime_error("deployment installation in progress; walking blocked");
    if (config.at("required_build").get<std::string>() != kBuildId)
        throw std::runtime_error("policy required_build does not match this plugin; install a paired release");
    auto manifest_path = path;
    manifest_path.replace_extension(".manifest.json");
    std::ifstream stream(manifest_path);
    if (!stream) throw std::runtime_error("missing policy manifest: " + manifest_path.string());
    const auto manifest = nlohmann::json::parse(stream);
    if (manifest.at("schema_version").get<int>() != 1 || manifest.at("build").get<std::string>() != kBuildId)
        throw std::runtime_error("incompatible policy manifest");
    if (Digest(manifest, "source_fingerprint") != kSourceFingerprint)
        throw std::runtime_error("policy manifest does not match the plugin source fingerprint");
    const auto model = ResolvePath(config.at("onnx_model_path").get<std::string>(), path.parent_path());
    if (model.extension() != ".onnx")
        throw std::runtime_error("CPU requires an ONNX model");
    const auto config_sha = Sha256File(path), model_sha = Sha256File(model);
    if (config_sha != Digest(manifest, "policy_config_sha256"))
        throw std::runtime_error("policy JSON SHA256 mismatch");
    if (model_sha != Digest(config, "onnx_model_sha256") || model_sha != Digest(manifest, "onnx_model_sha256"))
        throw std::runtime_error("CPU model SHA256 mismatch");
    if (Digest(config, "checkpoint_sha256") != Digest(manifest, "checkpoint_sha256"))
        throw std::runtime_error("checkpoint identity mismatch");
    if (std::filesystem::exists(path.parent_path() / ".installing"))
        throw std::runtime_error("deployment changed during validation");
    if (!config.contains("policy_source")) throw std::runtime_error("missing policy source");
    return model;
}
}  // namespace
}  // namespace mini_m5

bool OnnxPolicy::Load(const std::string& config_path) {
    ready_ = false;
    load_issue_.clear();
    std::ifstream in(config_path);
    if (!in) {
        load_issue_ = "cannot open policy config: " + config_path;
        std::cerr << "[MiniM5] cannot open config: " << config_path << std::endl;
        return false;
    }
    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        load_issue_ = e.what();
        std::cerr << "[MiniM5] bad json " << config_path << ": " << e.what() << std::endl;
        return false;
    }
    try {
        if (!j.contains("default_joint_pos") || !j["default_joint_pos"].is_array() ||
            j["default_joint_pos"].size() != kActionDim ||
            (j.contains("imu_ang_vel_sign") && (!j["imu_ang_vel_sign"].is_array() || j["imu_ang_vel_sign"].size() != 3))) {
            throw std::runtime_error("invalid HOME/IMU array dimensions");
        }
        if (j.value("inference_backend", std::string{}) != "cpu" ||
            !j.contains("onnx_model_path") || j.value("obs_dim", 0) != 63 ||
            !j.contains("obs_normalizer_mean") || !j.contains("obs_normalizer_std") ||
            j["obs_normalizer_mean"].size() != 63 || j["obs_normalizer_std"].size() != 63)
            throw std::runtime_error("CPU requires paired .onnx config with 63 normalization values");
        const auto model = mini_m5::VerifyPolicyArtifacts(config_path, j);
        normalizer_eps_ = j.value("obs_normalizer_eps", 0.01f);
        const int threads = j.value("cpu_intra_op_threads", 1);
        const auto feedback = j.at("action_feedback").get<std::string>();
        if (feedback != "raw" && feedback != "mean2") throw std::runtime_error("invalid action feedback");
        action_feedback_mean2_ = feedback == "mean2";
        action_feedback_mask_ = mini_m5::ActionFeedbackMask(j);
        if (!std::isfinite(normalizer_eps_) || normalizer_eps_ != 0.01f || threads < 1 || threads > 4)
            throw std::runtime_error("invalid CPU normalization/thread contract");
        for (std::size_t i = 0; i < normalizer_mean_.size(); ++i) {
            normalizer_mean_[i] = j["obs_normalizer_mean"][i].get<float>();
            normalizer_std_[i] = j["obs_normalizer_std"][i].get<float>();
            if (!std::isfinite(normalizer_mean_[i]) || !std::isfinite(normalizer_std_[i]) || normalizer_std_[i] < 0)
                throw std::runtime_error("invalid CPU normalization value");
        }
        if (!j.contains("action_scale") || !j["action_scale"].is_array() ||
            j["action_scale"].size() != static_cast<size_t>(kActionDim))
            throw std::runtime_error("18 explicit training-matched action scales required");
        for (int k = 0; k < kActionDim; ++k) action_scales_[k] = j["action_scale"][k].get<float>();
        action_clip_ = j.value("action_clip", 4.0f);
        shoulder_pitch_full_speed_ = j.value("shoulder_pitch_full_speed", 0.0f);
        shoulder_pitch_raw_limit_ = j.value("shoulder_pitch_raw_limit", action_clip_);
        hip_phase_arm_deg_ = j.value("hip_phase_arm_deg", 0.f);
        if (!std::isfinite(hip_phase_arm_deg_) || hip_phase_arm_deg_ < 0.f || hip_phase_arm_deg_ > 15.f)
            throw std::runtime_error("invalid hip-phase shoulder amplitude");
        hip_phase_arm_yaw_gate_ = j.value("hip_phase_arm_yaw_gate", true);
        heading_arm_gain_ = j.value("heading_arm_gain", 0.f);
        if (!std::isfinite(heading_arm_gain_) || heading_arm_gain_ < 0.f || heading_arm_gain_ > 1.f)
            throw std::runtime_error("invalid heading-arm gain");
        shoulder_motion_gate_ = j.value("shoulder_motion_gate", false);
        shoulder_command_gate_ = j.value("shoulder_command_gate", false);
        shoulder_stop_rate_ = j.value("shoulder_stop_rate", 0.0f);
        max_cmd_vx_ = j.value("max_cmd_vx", 0.3f);
        max_cmd_vy_ = j.value("max_cmd_vy", 0.0f);
        max_cmd_wz_ = j.value("max_cmd_wz", 0.35f);
        max_cmd_accel_vx_ = j.value("max_cmd_accel_vx", 0.3f);
        policy_dt_ = j.value("policy_dt", 0.02f);
        walk_cmd_threshold_ = j.value("walk_cmd_threshold", 0.02f);
        cmd_filter_tau_ = j.value("cmd_filter_tau", 0.0f);
        tilt_abort_rad_ = j.value("tilt_abort_rad", 0.7853981634f);
        const float stand_settle = j.value("stand_settle_s", 0.9f);
        action_delay_steps_ = j.value("action_delay_steps", 0);
        blend_steps_ = j.value("blend_steps", 150);
        for (int k = 0; k < kActionDim; ++k)
            default_joint_pos_[k] = j.at("default_joint_pos").at(k).get<float>();
        imu_ang_vel_sign_ = {1.0f, 1.0f, 1.0f};
        if (j.contains("imu_ang_vel_sign") && j["imu_ang_vel_sign"].is_array() &&
            j["imu_ang_vel_sign"].size() == 3) {
            for (int k = 0; k < 3; ++k) {
                imu_ang_vel_sign_[k] = j["imu_ang_vel_sign"][k].get<float>();
            }
        }
        imu_ang_vel_tau_ = j.value("imu_ang_vel_tau", 0.0f);
        imu_filt_inited_ = false;
        imu_ang_vel_filt_.fill(0.0f);
        const float max_joint_delta_rad = j.value("max_joint_delta_rad", 0.116f);
        // Convert the per-policy-step target limit to a rate shared by all output substeps.
        max_velocity_rad_s_ = max_joint_delta_rad / std::max(policy_dt_, 1.0e-6f);
        qdes_substeps_ = j.value("qdes_substeps", 2);
        qdes_smooth_taps_ = j.value("qdes_smooth_taps", 1);
        shoulder_motion_ = 0.0f;
        hip_arm_ = {};
        q_des_slew_inited_ = false;
        q_des_prev_.fill(0.0f);
        q_des_smooth_i_ = 0;
        for (auto& row : q_des_slew_hist_) {
            row.fill(0.0f);
        }
        if (!std::isfinite(policy_dt_) || std::fabs(policy_dt_ - 0.02f) > 1.0e-6f || qdes_substeps_ != 2 ||
            !std::isfinite(action_clip_) || action_clip_ <= 0.0f ||
            !std::isfinite(shoulder_pitch_full_speed_) || shoulder_pitch_full_speed_ < 0.0f ||
            !std::isfinite(shoulder_pitch_raw_limit_) || shoulder_pitch_raw_limit_ <= 0.0f ||
            !std::isfinite(shoulder_stop_rate_) || shoulder_stop_rate_ < 0.0f ||
            !std::isfinite(max_joint_delta_rad) || max_joint_delta_rad <= 0.0f ||
            !mini_m5::AllFinite(action_scales_) || !mini_m5::AllFinite(default_joint_pos_) ||
            !mini_m5::AllFinite(imu_ang_vel_sign_) ||
            !mini_m5::AllFinite(std::array<float, 8>{max_cmd_vx_, max_cmd_vy_, max_cmd_wz_,
                walk_cmd_threshold_, cmd_filter_tau_, tilt_abort_rad_, stand_settle, imu_ang_vel_tau_}) ||
            !std::isfinite(max_cmd_accel_vx_) || max_cmd_accel_vx_ <= 0 ||
            max_cmd_vx_ < 0 || max_cmd_vy_ < 0 || max_cmd_wz_ < 0 ||
            walk_cmd_threshold_ < 0 || cmd_filter_tau_ < 0 || imu_ang_vel_tau_ < 0 ||
            stand_settle < 0 || stand_settle > 60 ||
            qdes_smooth_taps_ < 1 || qdes_smooth_taps_ > kQdesSmoothTapsMax ||
            blend_steps_ < 0 || blend_steps_ > 3000 || action_delay_steps_ < 0 || action_delay_steps_ > 100 ||
            j.value("action_dim", kActionDim) != kActionDim) {
            throw std::runtime_error("invalid policy contract; require 50 Hz / 2 substeps");
        }
        for (const auto scale : action_scales_) if (scale < 0) throw std::runtime_error("negative action scale");
        for (const auto sign : imu_ang_vel_sign_) if (std::fabs(sign) != 1) throw std::runtime_error("IMU sign must be +/-1");
        settle_steps_ = static_cast<int>(std::ceil(stand_settle / policy_dt_));
        return LoadModel(model.string(), threads);
    } catch (const std::exception& e) {
        load_issue_ = e.what();
        std::cerr << "[MiniM5] invalid config: " << e.what() << '\n';
        return false;
    }
}

bool OnnxPolicy::LoadModel(const std::string& model_path, int threads) {
    ready_ = false;
    Reset();
    if (!std::filesystem::is_regular_file(model_path)) {
        load_issue_ = "CPU model not found: " + model_path;
        std::cerr << "[MiniM5] CPU model not found: " << model_path << '\n';
        return false;
    }
    try {
        network_ = mini_m5::LoadCpuNetwork(model_path, threads);
        inference_samples_ = 0;
    } catch (const std::exception& e) {
        load_issue_ = e.what();
        std::cerr << "[MiniM5] CPU load failed: " << e.what() << '\n';
        return false;
    }
    ready_ = true;
    std::cerr << "[MiniM5] backend=CPU model=" << model_path << " obs/act=63/18"
              << " threads=" << threads << " policy_dt=" << policy_dt_
              << " max_cmd_accel_vx=" << max_cmd_accel_vx_
              << " shoulder_full_speed=" << shoulder_pitch_full_speed_
              << " shoulder_stop_rate=" << shoulder_stop_rate_ << '\n';
    return true;
}
