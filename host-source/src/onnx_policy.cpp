#include "walk_cycle.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

float Clip(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}

}  // namespace

float OnnxPolicy::HipPhaseArm::Step(float hip, float hip_rate, float vx, float wz, float dt, float limit_deg, bool yaw_gate) {
    constexpr float pi = 3.14159265359f;
    center_ += (1.f - std::exp(-dt / .45f)) * (hip - center_);
    const float difference = hip - center_;
    age_ = std::min(age_ + dt, 1.f);
    const float side = std::abs(difference) > .035f ? std::copysign(1.f, difference) : side_;
    const bool cross = side != side_ && side_ != 0.f;
    if (cross && age_ >= .13f && age_ <= .53f) {
        half_period_ = swings_ > 0 ? .55f * half_period_ + .45f * age_ : age_;
        swings_ = std::min(2, swings_ + 1);
    } else if (cross || age_ > .53f) {
        swings_ = 0;
    }
    if (side != side_) age_ = 0.f;
    side_ = side;
    envelope_ = std::max(std::abs(difference), envelope_ * std::exp(-dt / .95f));
    const bool walking = swings_ >= 2 && age_ <= std::clamp(1.4f * half_period_, .18f, .53f)
                         && (!yaw_gate || std::abs(wz) <= .05f);
    const float x = std::min(std::abs(vx) / .20f, 1.f);
    const float demand = walking ? x * x * (3.f - 2.f * x) : 0.f;
    gate_ += (1.f - std::exp(-dt / .12f)) * (demand - gate_);
    const float time_scale = half_period_ / pi;
    const float degrees = vx < 0.f ? std::min(limit_deg, 12.f) : limit_deg;
    const float amplitude = std::min({3.f * time_scale, 30.f * time_scale * time_scale, degrees * pi / 180.f});
    const float phase = std::clamp((difference + .04f * hip_rate) / std::max(envelope_, .05f), -1.f, 1.f);
    const float error = amplitude * gate_ * phase - offset_;
    const float braking = std::sqrt(60.f * std::abs(error) + (15.f * dt) * (15.f * dt)) - 15.f * dt;
    const float wanted = std::copysign(std::min({std::abs(error) / dt, braking, 3.f}), error);
    velocity_ += std::clamp(wanted - velocity_, -30.f * dt, 30.f * dt);
    offset_ += velocity_ * dt;
    return offset_;
}

void OnnxPolicy::ClearActionDelay() {
    action_delay_.clear();
    applied_action_.fill(0.0f);
}

void OnnxPolicy::ClearActions() {
    last_action_.fill(0.0f);
    previous_action_.fill(0.0f);
    action_.fill(0.0f);
    ClearActionDelay();
    // Keep target history while standing to avoid a discontinuity on the next step.
}

void OnnxPolicy::TransitionTo(DeployState next, const char* reason) {
    if (next == deploy_state_) {
        return;
    }
    const auto state_name = [](DeployState state) {
        switch (state) {
            case DeployState::kBlend:
                return "BLEND";
            case DeployState::kHome:
                return "HOME";
            case DeployState::kWalk:
                return "WALK";
            case DeployState::kSettle:
                return "SETTLE";
            case DeployState::kTiltHome:
                return "TILT_HOME";
        }
        return "UNKNOWN";
    };
    std::cerr << "[MiniM5] state " << state_name(deploy_state_) << " -> "
              << state_name(next) << " (" << reason << ")" << std::endl;
    deploy_state_ = next;
}

bool OnnxPolicy::entry_complete() const {
    return entry_reached_ && blend_captured_ && (blend_steps_ <= 0 || blend_i_ >= blend_steps_);
}

void OnnxPolicy::Reset() {
    obs_.fill(0.0f);
    target_.fill(0.0f);
    cmd_filt_vx_ = 0.0f;
    imu_filt_inited_ = false;
    imu_ang_vel_filt_.fill(0.0f);
    settle_i_ = 0;
    deploy_state_ = DeployState::kBlend;
    blend_i_ = 0;
    blend_tick_ = 0;
    blend_captured_ = false;
    entry_reached_ = false;
    blend_done_logged_ = false;
    ClearActions();
    shoulder_motion_ = 0.0f;
    hip_arm_ = {};
    heading_latched_ = false;
    heading_error_ = 0.0f;
    q_des_slew_inited_ = false;
    q_des_prev_.fill(0.0f);
    q_des_smooth_i_ = 0;
    for (auto& row : q_des_slew_hist_) {
        row.fill(0.0f);
    }
}

bool OnnxPolicy::Step(mini_m5::ControllerState& bus, const std::array<float, 3>& cmd_mps,
                      bool hold_entry, bool reset_command) {
    if (!ready_ || !mini_m5::AllFinite(cmd_mps) || !mini_m5::AllFinite(bus.rpy) ||
        !mini_m5::AllFinite(bus.baseAngVel) || !mini_m5::AllFinite(bus.motors_pos_cur) ||
        !mini_m5::AllFinite(bus.motors_vel_cur)) {
        return false;
    }
    std::array<float, 3> cmd = {
        Clip(cmd_mps[0], -max_cmd_vx_, max_cmd_vx_),
        Clip(cmd_mps[1], -max_cmd_vy_, max_cmd_vy_),
        Clip(cmd_mps[2], -max_cmd_wz_, max_cmd_wz_),
    };
    const bool blending = hold_entry || !entry_complete();
    const bool tilt_guard_on = tilt_abort_rad_ > 1.0e-6f;
    const bool tilted =
        tilt_guard_on &&
        (std::fabs(static_cast<float>(bus.rpy[0])) > tilt_abort_rad_ ||
         std::fabs(static_cast<float>(bus.rpy[1])) > tilt_abort_rad_);
    // Reset on safety stops and entry; never accumulate a hidden command during blending.
    if (reset_command || blending || tilted) cmd_filt_vx_ = 0.0f;
    if (blending || tilted) {
        cmd.fill(0.0f);
    } else {
        const float alpha = cmd_filter_tau_ > 1.0e-6f
            ? policy_dt_ / std::max(cmd_filter_tau_, policy_dt_) : 1.0f;
        const float delta = alpha * (cmd[0] - cmd_filt_vx_);
        const float max_delta = max_cmd_accel_vx_ * policy_dt_;
        cmd_filt_vx_ += Clip(delta, -max_delta, max_delta);
        cmd[0] = cmd_filt_vx_;
    }
    // The shaped command keeps walking active throughout normal braking.
    const float speed =
        std::fabs(cmd[0]) + std::fabs(cmd[1]) + std::fabs(cmd[2]);
    const bool walk_requested = speed > walk_cmd_threshold_;

    if (tilted) {
        const bool entering_tilt = deploy_state_ != DeployState::kTiltHome;
        TransitionTo(DeployState::kTiltHome, "tilt abort; hold HOME");
        if (entering_tilt) {
            std::cerr << "[MiniM5] tilt roll/pitch=" << bus.rpy[0] << "/"
                      << bus.rpy[1] << std::endl;
        }
        settle_i_ = 0;
    } else if (blending) {
        TransitionTo(DeployState::kBlend, "entry blend");
        settle_i_ = 0;
    } else {
        switch (deploy_state_) {
            case DeployState::kBlend:
            case DeployState::kTiltHome:
            case DeployState::kHome:
                TransitionTo(
                    walk_requested ? DeployState::kWalk : DeployState::kHome,
                    walk_requested ? "command above threshold"
                                   : "no walk command");
                break;
            case DeployState::kWalk:
                if (!walk_requested) {
                    settle_i_ = 0;
                    TransitionTo(
                        settle_steps_ > 0 ? DeployState::kSettle
                                          : DeployState::kHome,
                        settle_steps_ > 0 ? "zero-command foot settle"
                                          : "settle disabled");
                }
                break;
            case DeployState::kSettle:
                if (walk_requested) {
                    TransitionTo(
                        DeployState::kWalk, "command resumed during settle");
                } else if (settle_i_ >= settle_steps_) {
                    TransitionTo(DeployState::kHome, "foot settle complete");
                }
                break;
        }
    }

    const bool walking = deploy_state_ == DeployState::kWalk;
    const bool settling = deploy_state_ == DeployState::kSettle;
    if (reset_command || blending || tilted) {
        heading_latched_ = false;
        heading_error_ = 0.0f;
    } else if (heading_arm_gain_ > 0.f) {
        const bool straight = std::fabs(cmd[0]) > 0.05f && std::fabs(cmd[1]) <= 0.03f && std::fabs(cmd[2]) <= 0.02f;
        const float yaw = static_cast<float>(bus.rpy[2]);
        if (!straight) {
            heading_latched_ = false;
            heading_error_ = 0.0f;
        } else {
            if (!heading_latched_) {
                heading_target_ = yaw;
                heading_error_ = 0.0f;
                heading_latched_ = true;
            }
            const float delta = heading_target_ - yaw;
            const float wrapped = std::atan2(std::sin(delta), std::cos(delta));
            const float alpha = 1.f - std::exp(-policy_dt_ / 0.5f);
            heading_error_ += alpha * (wrapped - heading_error_);
            if (std::fabs(heading_error_) >= 2.f * 3.14159265359f / 180.f) {
                cmd[2] = heading_arm_gain_ * Clip(heading_error_, -0.15f, 0.15f);
            } else {
                cmd[2] = 0.0f;
            }
        }
    }
    BuildObs(bus, cmd, walking);
    // Hip-phase playback replaces both shoulder targets after ComputeTarget.
    if (hip_phase_arm_deg_ <= 0.f) {
        shoulder_scale_factor_ = shoulder_command_gate_
            ? static_cast<float>(walking && (cmd[0] != 0.0f || cmd[1] != 0.0f || cmd[2] != 0.0f))
            : mini_m5::ShoulderPitchScale(walking ? cmd[0] : 0.0f, shoulder_pitch_full_speed_);
        if (shoulder_motion_gate_) {
            float square_sum = 0.0f;
            for (int k = 0; k < 12; ++k) {
                const float velocity = static_cast<float>(bus.motors_vel_cur[kBusMap[k]]);
                square_sum += velocity * velocity;
            }
            const float x = std::clamp((std::sqrt(square_sum / 12.0f) - 0.2f) / 0.4f, 0.0f, 1.0f);
            const float desired = x * x * (3.0f - 2.0f * x);
            shoulder_motion_ += (1.0f - std::exp(-policy_dt_ / 0.15f)) * (desired - shoulder_motion_);
            shoulder_scale_factor_ *= shoulder_motion_;
        }
    }
    // Blend/tilt protection use HOME interpolation; normal zero commands retain closed-loop recovery.
    if (deploy_state_ == DeployState::kTiltHome || blending) {
        ClearActions();
    } else if (!Infer()) {
        return false;
    } else {
        if (action_delay_steps_ <= 0) {
            applied_action_ = action_;
            action_delay_.clear();
        } else {
            action_delay_.push_back(action_);
            if (static_cast<int>(action_delay_.size()) > action_delay_steps_) {
                applied_action_ = action_delay_.front();
                action_delay_.pop_front();
            } else {
                applied_action_.fill(0.0f);
            }
        }
        if (settling) {
            ++settle_i_;
        }
    }
    if (!blend_done_logged_ && entry_complete()) {
        blend_done_logged_ = true;
        std::cerr << "[MiniM5] blend done -> policy takes over; Lhip/Lknee="
                  << bus.motors_pos_cur[kBusMap[2]] << "/"
                  << bus.motors_pos_cur[kBusMap[3]] << " home="
                  << default_joint_pos_[2] << "/" << default_joint_pos_[3]
                  << std::endl;
    }
    // Send the first substep now; Tick sends the remaining substeps.
    ComputeTarget();
    if (hip_phase_arm_deg_ > 0.f) {
        float reference = 0.f;
        if (tilted || blending || reset_command) {
            hip_arm_ = {};
        } else {
            const float hip = .5f * (bus.motors_pos_cur[kBusMap[8]] - bus.motors_pos_cur[kBusMap[2]]);
            const float rate = .5f * (bus.motors_vel_cur[kBusMap[8]] - bus.motors_vel_cur[kBusMap[2]]);
            reference = hip_arm_.Step(hip, rate, walking ? cmd[0] : 0.f, cmd[2], policy_dt_, hip_phase_arm_deg_,
                                      hip_phase_arm_yaw_gate_);
        }
        target_[12] = default_joint_pos_[12] + reference;
        target_[15] = default_joint_pos_[15] - reference;
    }
    UpdateCommand(bus);
    return true;
}

void OnnxPolicy::Tick(mini_m5::ControllerState& bus) {
    if (!ready_) {
        return;
    }
    UpdateCommand(bus);
}

void OnnxPolicy::ComputeTarget() {
    for (int k = 0; k < kActionDim; ++k) {
        float offset = applied_action_[k] * action_scales_[k];
        if (k == 12 || k == 15) {
            offset = Clip(applied_action_[k], -shoulder_pitch_raw_limit_,
                          shoulder_pitch_raw_limit_) * action_scales_[k] * shoulder_scale_factor_;
        }
        float requested = default_joint_pos_[k] + offset;
        if ((k == 12 || k == 15) && shoulder_scale_factor_ == 0.0f && shoulder_stop_rate_ > 0.0f &&
            deploy_state_ != DeployState::kBlend && deploy_state_ != DeployState::kTiltHome) {
            const float limit = shoulder_stop_rate_ * policy_dt_;
            // Match training: return from the issued, slew-limited target,
            // not an earlier request that the shoulder has not reached.
            const float previous = q_des_slew_inited_ ? q_des_prev_[k] : target_[k];
            requested = previous + Clip(requested - previous, -limit, limit);
        }
        target_[k] = requested;
    }
}

void OnnxPolicy::BuildObs(
    const mini_m5::ControllerState& bus, const std::array<float, 3>& cmd_mps, bool walking) {
    int i = 0;
    // Apply the configured gyro signs and optional gyro filter.
    const float alpha =
        (imu_ang_vel_tau_ > 1.0e-6f)
            ? Clip(policy_dt_ / imu_ang_vel_tau_, 0.0f, 1.0f)
            : 1.0f;
    for (int k = 0; k < 3; ++k) {
        const float raw =
            static_cast<float>(bus.baseAngVel[k]) * imu_ang_vel_sign_[k];
        if (!imu_filt_inited_) {
            imu_ang_vel_filt_[k] = raw;
        } else {
            imu_ang_vel_filt_[k] += alpha * (raw - imu_ang_vel_filt_[k]);
        }
        obs_[i++] = imu_ang_vel_filt_[k];
    }
    imu_filt_inited_ = true;
    // projected_gravity (3)
    for (double component : bus.PolicyGravity()) {
        obs_[i++] = static_cast<float>(component);
    }
    // Joint positions relative to the policy home pose.
    for (int k = 0; k < kActionDim; ++k) {
        const int bus_i = kBusMap[k];
        obs_[i++] = static_cast<float>(bus.motors_pos_cur[bus_i]) - default_joint_pos_[k];
    }
    // joint_vel (18), in the same policy joint order as joint_pos.
    for (int k = 0; k < kActionDim; ++k) {
        obs_[i++] = static_cast<float>(bus.motors_vel_cur[kBusMap[k]]);
    }
    // Clipped action history in policy order.
    for (int k = 0; k < kActionDim; ++k) {
        obs_[i++] = action_feedback_mean2_
            ? 0.5f * (last_action_[k] + previous_action_[k]) : last_action_[k];
    }
    // command (3): walking command or zero. Infer() applies checkpoint normalization.
    if (walking) {
        obs_[i++] = cmd_mps[0];
        obs_[i++] = cmd_mps[1];
        obs_[i++] = cmd_mps[2];
    } else {
        obs_[i++] = 0.0f;
        obs_[i++] = 0.0f;
        obs_[i++] = 0.0f;
    }
}

bool OnnxPolicy::Infer() {
    // Invalid observations fail the controller rather than reuse a stale action.
    for (int k = 0; k < kObsDim; ++k) {
        if (!std::isfinite(obs_[k])) {
            if (nan_obs_warn_n_++ < 3) {
                std::cerr << "[MiniM5] WARN: obs[" << k
                          << "] not finite; skip this inference" << std::endl;
            }
            return false;
        }
    }
    try {
        std::array<float, 63> normalized{};
        for (std::size_t i = 0; i < normalized.size(); ++i)
            normalized[i] = (obs_[i] - normalizer_mean_[i]) / (normalizer_std_[i] + normalizer_eps_);
        if (!network_) return false;
        const auto out = network_->Run(normalized);
        ++inference_samples_;
        for (int k = 0; k < kActionDim; ++k) {
            if (!std::isfinite(out[k])) {
                std::cerr << "[MiniM5] non-finite policy output\n";
                return false;
            }
        }
        for (int k = 0; k < kActionDim; ++k) {
            const float a = out[k];
            action_[k] = Clip(a, -action_clip_, action_clip_);
            previous_action_[k] = last_action_[k];
            last_action_[k] = action_feedback_mask_[k] ? 0.0f : action_[k];
        }
    } catch (const std::exception& e) {
        std::cerr << "[MiniM5] infer failed: " << e.what() << std::endl;
        return false;
    }
    return true;
}

void OnnxPolicy::UpdateCommand(mini_m5::ControllerState& bus) {
    if (!blend_captured_) {
        for (int k = 0; k < kActionDim; ++k) {
            blend_from_[k] = static_cast<float>(bus.motors_pos_cur[kBusMap[k]]);
        }
        blend_captured_ = true;
        std::cerr << "[MiniM5] blend from Lhip/Lknee=" << blend_from_[2] << "/"
                  << blend_from_[3] << " -> home " << default_joint_pos_[2] << "/"
                  << default_joint_pos_[3] << std::endl;
    }
    float alpha = 1.0f;
    if (blend_steps_ > 0 && blend_i_ < blend_steps_) {
        // Count output substeps so the blend duration is independent of the output rate.
        if (++blend_tick_ >= qdes_substeps_) {
            blend_tick_ = 0;
            ++blend_i_;
        }
        const float t = static_cast<float>(blend_i_) / static_cast<float>(blend_steps_);
        alpha = 0.5f * (1.0f - std::cos(t * static_cast<float>(M_PI)));
    }
    const float delta_limit =
        max_velocity_rad_s_ * policy_dt_ / static_cast<float>(qdes_substeps_);
    float entry_error = 0;
    for (int k = 0; k < kActionDim; ++k) {
        const int bus_i = kBusMap[k];
        float q_des = blend_from_[k] * (1.0f - alpha) + target_[k] * alpha;
        if (delta_limit > 1.0e-6f) {
            if (!q_des_slew_inited_) {
                q_des_prev_[k] = blend_from_[k];
            }
            const float d = Clip(q_des - q_des_prev_[k], -delta_limit, delta_limit);
            q_des = q_des_prev_[k] + d;
            q_des_prev_[k] = q_des;
        }
        if (qdes_smooth_taps_ > 1) {
            if (!q_des_slew_inited_) {
                for (int t = 0; t < qdes_smooth_taps_; ++t) {
                    q_des_slew_hist_[t][k] = q_des;
                }
            } else {
                q_des_slew_hist_[q_des_smooth_i_][k] = q_des;
            }
            float acc = 0.0f;
            for (int t = 0; t < qdes_smooth_taps_; ++t) {
                acc += q_des_slew_hist_[t][k];
            }
            q_des = acc / static_cast<float>(qdes_smooth_taps_);
        }
        bus.motors_pos_des[bus_i] = static_cast<double>(q_des);
        entry_error = std::max(entry_error, std::fabs(q_des - default_joint_pos_[k]));
    }
    q_des_slew_inited_ = true;
    // The controller owns measured joint, tilt and gyro readiness checks.
    if (!entry_reached_) entry_reached_ = entry_error < 0.001f;
    if (qdes_smooth_taps_ > 1) {
        q_des_smooth_i_ = (q_des_smooth_i_ + 1) % qdes_smooth_taps_;
    }
}
