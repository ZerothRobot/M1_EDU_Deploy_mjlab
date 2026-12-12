#include "walk_cycle.h"
#include "m1_policy.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>

#include <geometry_msgs/msg/twist.hpp>
#include <hardware/msg/kinematic_state.hpp>
#include <plan/msg/biped_motion_cmd.hpp>
#include <plugin_base.hpp>
#include <rcl/arguments.h>
#include <rclcpp/exceptions.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/u_int64.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/u_int8_multi_array.hpp>

namespace walking {
using namespace std::chrono_literals;
using Angles = std_msgs::msg::Float32MultiArray;
using Bool = std_msgs::msg::Bool;
using Imu = sensor_msgs::msg::Imu;
using JointFrame = hardware::msg::KinematicState;
using Joy = sensor_msgs::msg::Joy;
using Lease = std_msgs::msg::UInt64;
using Mode = std_msgs::msg::UInt8;
using Torque = std_msgs::msg::UInt8MultiArray;
using Motion = plan::msg::BipedMotionCmd;
using Twist = geometry_msgs::msg::Twist;
constexpr char kKpPending[] = "/run/m1-edu-walk-kp.pending";

class AbiPolicy {
public:
    AbiPolicy(const std::string& library, const std::string& profile)
        : library_(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL)),
          reset_(Resolve<decltype(reset_)>("m1_policy_reset")),
          step_(Resolve<decltype(step_)>("m1_policy_step")),
          instance_(nullptr, Resolve<decltype(&m1_policy_destroy)>("m1_policy_destroy")) {
        const auto create = Resolve<decltype(&m1_policy_create)>("m1_policy_create");
        instance_.reset(create(M1_POLICY_ABI_VERSION, sizeof(m1_policy_input), profile.c_str()));
        if (!instance_) throw std::runtime_error("ABI v1 policy rejected profile: " + profile);
    }

    void reset() {
        reset_(instance_.get());
        ready_ = false;
    }

    bool next(mini_m5::ControllerState& state, const Command& command) {
        m1_policy_input input{};
        std::copy(state.motors_pos_cur.begin(), state.motors_pos_cur.end(), input.position_rad);
        std::copy(state.motors_vel_cur.begin(), state.motors_vel_cur.end(), input.velocity_rad_s);
        std::copy(state.rpy.begin(), state.rpy.end(), input.roll_pitch_yaw_rad);
        std::copy(state.baseAngVel.begin(), state.baseAngVel.end(), input.body_gyro_rad_s);
        const auto gravity = state.PolicyGravity();
        std::copy(gravity.begin(), gravity.end(), input.body_gravity);
        std::copy(command.begin(), command.end(), input.command);
        const auto status = step_(instance_.get(), &input, state.motors_pos_des.data());
        ready_ = status == M1_POLICY_WALKING;
        return (status == M1_POLICY_ENTERING || ready_) && mini_m5::AllFinite(state.motors_pos_des);
    }

    bool ready() const { return ready_; }

private:
    template <typename Function>
    Function Resolve(const char* name) {
        if (!library_) throw std::runtime_error(dlerror());
        dlerror();
        const auto symbol = dlsym(library_.get(), name);
        if (const auto* error = dlerror()) throw std::runtime_error(error);
        if (!symbol) throw std::runtime_error(std::string("missing ABI v1 symbol: ") + name);
        return reinterpret_cast<Function>(symbol);
    }

    struct CloseLibrary {
        void operator()(void* library) const { dlclose(library); }
    };
    std::unique_ptr<void, CloseLibrary> library_;
    decltype(&m1_policy_reset) reset_;
    decltype(&m1_policy_step) step_;
    std::unique_ptr<m1_policy, decltype(&m1_policy_destroy)> instance_;
    bool ready_ = false;
};

class Worker final : public joyin::PluginBase {
public:
    Worker(const nlohmann::json& cfg, void* logger) : PluginBase(cfg,logger), cfg_(cfg) {}
    void initialize() override {
        const auto& c = cfg_.contains("biz_config") ? cfg_.at("biz_config") : cfg_;
        const auto read = [](const std::string& file) { return nlohmann::json::parse(std::ifstream(file)); };
        cycle_.calibration = mini_m5::Calibration::Parse(read(c.at("core_config_path")),read(c.at("offset_config_path")));
        if (!cycle_.calibration.gravity_calib_wxyz)
            throw std::runtime_error("walk gravity calibration unavailable");
        const std::string profile = c.at("policy_config_path");
        if (c.contains("policy_abi_library")) {
            const std::string library = c.at("policy_abi_library");
            const auto policy_meta = read(profile);
            command_limits_ = {policy_meta.value("max_cmd_vx", 0.3f),
                               policy_meta.value("max_cmd_vy", 0.0f),
                               policy_meta.value("max_cmd_wz", 0.35f)};
            abi_ = std::make_unique<AbiPolicy>(library, profile);
            RCLCPP_INFO(rclcpp::get_logger("m1_walk_policy"), "ABI v1 loaded library=%s profile=%s checkpoint_sha256=%s",
                        library.c_str(), profile.c_str(), policy_meta.at("checkpoint_sha256").get_ref<const std::string&>().c_str());
        } else {
            if (!cycle_.policy.Load(profile))
                throw std::runtime_error("walk policy unavailable: " + cycle_.policy.load_issue());
            command_limits_ = cycle_.policy.command_limits();
        }
        auto node = joyin::getGlobalNodePtr();
        const auto sensor = rclcpp::SensorDataQoS().keep_last(1);
        // The dedicated walk plugman uses the default mutually exclusive group.
        available_=node->create_publisher<std_msgs::msg::Bool>("walk_policy/available",sensor);
        candidate_ = node->create_publisher<Angles>("walk_policy/candidate",sensor);
        inputs_.push_back(node->create_subscription<JointFrame>("HardwareKinematic_topic",sensor,[this](JointFrame::ConstSharedPtr m) {
            joints_at_ = cycle_.joints(m->joint_angles.data,m->joint_velocities.data) ? Clock::now() : Clock::time_point{};
        }));
        inputs_.push_back(node->create_subscription<Imu>("HardwareImuBipedMotion_topic",sensor,[this](Imu::ConstSharedPtr m) {
            const auto& q=m->orientation; const auto& w=m->angular_velocity; const auto& r=m->orientation_covariance;
            imu_at_ = cycle_.imu({r[0],r[1],r[2]},{w.x,w.y,w.z},{q.w,q.x,q.y,q.z}) ? Clock::now() : Clock::time_point{};
            if (imu_at_ == Clock::time_point{}) tilt_shadow_.reset();
            else if (lease_ && !failed_)
                tilt_shadow_.observe(imu_at_, cycle_.state.rpy[0], cycle_.state.rpy[1], w.x, w.y);
        }));
        inputs_.push_back(node->create_subscription<Lease>("walk_policy/lease",1,[this](Lease::ConstSharedPtr m) {
            if (m->data!=lease_) { reset(); lease_=m->data; entered_=Clock::now(); }
            lease_at_=Clock::now();
        }));
        const auto hold_qos = rclcpp::QoS(1).reliable().transient_local();
        // Humble's intra-process subscriptions require volatile durability.
        rclcpp::SubscriptionOptions hold_options;
        hold_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
        inputs_.push_back(node->create_subscription<Bool>("walk_policy/hold", hold_qos,
            [this](Bool::ConstSharedPtr m) { hold_ = m->data; }, hold_options));
        // Select one command source at startup. Inputs never arm the worker.
        const auto source = c.value("command_source",std::string("joy"));
        if (source=="joy") {
            inputs_.push_back(node->create_subscription<Joy>("/joy_filter_bt",rclcpp::QoS(1).reliable(),[this](Joy::ConstSharedPtr m) {
                if (m->axes.size()<=3) { cmd_at_={}; return; }
                set_command({std::clamp(m->axes[1],-1.f,1.f)*command_limits_[0],0,
                             std::clamp(m->axes[3],-1.f,1.f)*command_limits_[2]});
            }));
        } else if (source=="cmd_vel") {
            inputs_.push_back(node->create_subscription<Twist>("cmd_vel",sensor,[this](Twist::ConstSharedPtr m) {
                set_command({float(m->linear.x),float(m->linear.y),float(m->angular.z)});
            }));
        } else { throw std::runtime_error("unknown walking command source"); }
        timer_=node->create_wall_timer(10ms,[this]{ tick(); });
    }
    void reset() override { if (abi_) abi_->reset(); else cycle_.reset(); tilt_shadow_.reset(); cmd_={}; cmd_at_={}; lease_=0; failed_=false; last_tick_={}; }
    void shutdown() override { timer_.reset(); inputs_.clear(); candidate_.reset(); }
private:
    bool ready() const { return abi_ ? abi_->ready() : cycle_.ready(); }

    void set_command(Command v) {
        if (!mini_m5::AllFinite(v)) { cmd_at_={}; return; }
        cmd_=v; cmd_at_=Clock::now();
    }
    void tick() {
        const auto now=Clock::now();
        const bool fresh = now-joints_at_<=200ms && now-imu_at_<=200ms;
        if (now-available_at_>=100ms) {
            std_msgs::msg::Bool status;
            status.data=fresh && !failed_;
            available_->publish(status);
            available_at_=now;
        }
        if (!lease_ || failed_) return;
        if (!ready() && now-entered_>90s) { failed_=true; return; }
        // A late callback is not a fall. Keep the lease and try again next tick.
        if (now-lease_at_>200ms || !fresh) return;
        last_tick_=now;
        // A centered stick is a stand-in-place command. Leaving the walk is a separate hold.
        const Command command = (hold_ || cmd_at_ == Clock::time_point{} || now - cmd_at_ > 500ms)
            ? Command{} : cmd_;
        if (const auto event = tilt_shadow_.tick(now)) {
            RCLCPP_INFO(rclcpp::get_logger("m1_walk_policy"),
                "tilt_shadow t_mono_s=%.6f tilt_deg=%.2f gyro_xy_rad_s=%.3f",
                std::chrono::duration<double>(event->time.time_since_epoch()).count(),
                event->tilt_deg, event->gyro_xy);
        }
        if (!(abi_ ? abi_->next(cycle_.state, command) : cycle_.next(command))) { failed_=true; return; }
        const auto raw=mini_m5::ToHardware(cycle_.state.motors_pos_des,cycle_.calibration.offsets);
        Angles msg;
        msg.layout.dim.resize(1);
        msg.layout.dim[0].label=std::to_string(lease_)+":"+std::to_string(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
        msg.layout.dim[0].size=msg.layout.dim[0].stride=raw.size();
        msg.data.assign(raw.begin(),raw.end());
        candidate_->publish(msg);
    }
    nlohmann::json cfg_;
    WalkCycle cycle_;
    std::unique_ptr<AbiPolicy> abi_;
    Command command_limits_{};
    TiltShadow tilt_shadow_;
    Command cmd_{};
    uint64_t lease_=0;
    bool failed_=false, hold_=false;
    Clock::time_point joints_at_{}, imu_at_{}, lease_at_{}, cmd_at_{}, last_tick_{};
    std::vector<rclcpp::SubscriptionBase::SharedPtr> inputs_;
    Clock::time_point entered_{}, available_at_{};
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr available_;
    rclcpp::Publisher<Angles>::SharedPtr candidate_;
    rclcpp::TimerBase::SharedPtr timer_;
};

class Handoff final : public joyin::PluginBase {
public:
    Handoff(const nlohmann::json& cfg, void* logger) : PluginBase(cfg, logger) {
        node_ = joyin::getGlobalNodePtr();
        const auto& routing = cfg.at("routing");
        if (routing != "m1_control" || std::string(node_->get_fully_qualified_name()) != "/control")
            throw std::runtime_error("expected the generated /control startup configuration");

        // Stock plugman accepts exactly one JSON path. Its factories run serially
        // before plugin initialization and executor spin. Only this first factory
        // installs the node-scoped rules, once, for the lifetime of this context.
        auto ctx = node_->get_node_base_interface()->get_context()->get_rcl_context();
        const char* args[] = {"plugman", "control_pm.json", "--ros-args",
            "-r", "control:/ControlMotorAngles_topic:=/walk_policy/primary_angles",
            "-r", "control:/ControlEnableMotor_topic:=/walk_policy/primary_torque",
            "-r", "control:/walk_policy/torque_out:=/ControlEnableMotor_topic",
            "-r", "control:/joy_filter_bt:=/walk_policy/primary_joy",
            "-r", "control:/walk_policy/actuator_out:=/ControlMotorAngles_topic",
            "-r", "control:/walk_policy/operator_in:=/joy_filter_bt"};
        if (rcl_arguments_get_count_unparsed(&ctx->global_arguments) != 2 ||
            rcl_arguments_get_count_unparsed_ros(&ctx->global_arguments) != 0)
            throw std::runtime_error("expected plugman CONFIG with no additional ROS arguments");
        auto parsed = rcl_get_zero_initialized_arguments();
        auto rc = rcl_parse_arguments(static_cast<int>(std::size(args)), args, rcl_get_default_allocator(), &parsed);
        if (rc != RCL_RET_OK) rclcpp::exceptions::throw_from_rcl_error(rc, "invalid control topic remaps");
        std::swap(ctx->global_arguments, parsed);
        rc = rcl_arguments_fini(&parsed);
        if (rc != RCL_RET_OK) rclcpp::exceptions::throw_from_rcl_error(rc, "release original launch arguments");
        auto topics = node_->get_node_topics_interface();
        if (topics->resolve_topic_name("ControlMotorAngles_topic") != "/walk_policy/primary_angles" ||
            topics->resolve_topic_name("ControlEnableMotor_topic") != "/walk_policy/primary_torque" ||
            topics->resolve_topic_name("walk_policy/torque_out") != "/ControlEnableMotor_topic" ||
            topics->resolve_topic_name("joy_filter_bt") != "/walk_policy/primary_joy" ||
            topics->resolve_topic_name("walk_policy/actuator_out") != "/ControlMotorAngles_topic" ||
            topics->resolve_topic_name("walk_policy/operator_in") != "/joy_filter_bt")
            throw std::runtime_error("control topic routing was not applied");
    }
    void initialize() override {
        // Inspect the public motor bus independently of the /control startup remaps.
        auto options = rclcpp::NodeOptions().context(node_->get_node_base_interface()->get_context())
            .use_global_arguments(false).enable_rosout(false)
            .start_parameter_services(false).start_parameter_event_publisher(false);
        graph_ = std::make_shared<rclcpp::Node>("walk_wire_graph", options);
        auto latched = rclcpp::QoS(1).reliable().transient_local();
        auto sensor = rclcpp::SensorDataQoS().keep_last(1);
        // The vendor enables intra-process communication on the control node.
        rclcpp::PublisherOptions po;
        rclcpp::SubscriptionOptions so;
        po.use_intra_process_comm = so.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
        base_ = node_->create_publisher<Bool>("ControlBaselineMotionEnable_topic", latched, po);
        lease_ = node_->create_publisher<Lease>("walk_policy/lease", 1);
        selected_ = node_->create_publisher<Angles>("walk_policy/actuator_out", sensor);
        primary_joy_ = node_->create_publisher<Joy>("walk_policy/primary_joy", rclcpp::QoS(1).reliable());
        mode_request_ = node_->create_publisher<Mode>("MotionEnableMotor_topic", rclcpp::QoS(1).reliable());
        torque_ = node_->create_publisher<Torque>("walk_policy/torque_out", rclcpp::QoS(1).reliable(), po);
        inputs_.push_back(node_->create_subscription<Torque>("walk_policy/primary_torque",
            rclcpp::QoS(1).reliable(), [this](Torque::ConstSharedPtr m) { primaryTorque(*m); }, so));
        hold_ = node_->create_publisher<Bool>("walk_policy/hold", latched, po);
        Bool hold;
        hold.data = false;
        hold_->publish(hold);
        inputs_.push_back(node_->create_subscription<Bool>("ControlBaselineMotionActive_topic", latched,
            [this](Bool::ConstSharedPtr m) { acknowledge(m->data); }, so));
        inputs_.push_back(node_->create_subscription<Motion>("ControlBipedMotionFeedback_topic", sensor,
            [this](Motion::ConstSharedPtr m) {
                feedback(*m);
            }));
        inputs_.push_back(node_->create_subscription<Bool>("walk_policy/available", sensor,
            [this](Bool::ConstSharedPtr m) { available_ = m->data ? Clock::now() : Clock::time_point{}; }));
        inputs_.push_back(node_->create_subscription<Imu>("HardwareImuBipedMotion_topic", sensor,
            [this](Imu::ConstSharedPtr m) {
                const auto& r = m->orientation_covariance;
                const auto& w = m->angular_velocity;
                if (!std::isfinite(r[0]) || !std::isfinite(r[1]) ||
                    !std::isfinite(w.x) || !std::isfinite(w.y)) {
                    imu_at_ = {};
                    if (owned() || recoveryInProgress()) fault("invalid IMU");
                    return;
                }
                roll_ = r[0];
                pitch_ = r[1];
                gyro_x_ = w.x;
                gyro_y_ = w.y;
                imu_at_ = Clock::now();
            }, so));
        inputs_.push_back(node_->create_subscription<Angles>("walk_policy/primary_angles", sensor,
            [this](Angles::ConstSharedPtr m) {
                if (owned() || phase_ == Phase::FaultLatched || phase_ == Phase::RecoveryPending ||
                    (phase_ == Phase::Recovering && !recovery_enabled_)) return;
                selected_->publish(*m);
            }));
        inputs_.push_back(node_->create_subscription<Angles>("walk_policy/candidate", sensor,
            [this](Angles::ConstSharedPtr m) { candidate(*m); }));
        inputs_.push_back(node_->create_subscription<Joy>("walk_policy/operator_in", rclcpp::QoS(1).reliable(),
            [this](Joy::ConstSharedPtr m) { joy(*m); }));
        tick_ = node_->create_wall_timer(20ms, [this] { tick(); });
    }
    void shutdown() override {
        if (phase_ != Phase::Idle && phase_ != Phase::FaultLatched)
            fault("handoff shutdown");
        tick_.reset();
        inputs_.clear();
    }
private:
    enum class Phase { Idle, Releasing, Walking, Settling, Returning,
                       FaultLatched, RecoveryPending, Recovering };
    static constexpr auto kTargetTimeout = 150ms;
    static constexpr auto kImuTimeout = 200ms;
    static constexpr auto kControlTimeout = 450ms;
    static constexpr auto kSettlingTimeout = 8s;
    static constexpr auto kRecoveryStartTimeout = 2s;
    static constexpr auto kRecoveryTimeout = 45s;
    static constexpr uint8_t kMotorOff = 0;
    static constexpr uint8_t kMotorOn = 1;
    static constexpr uint8_t kBipedHold = 2;
    static constexpr uint8_t kNoMotorGroupsEnabled = 0;
    static constexpr uint8_t kDisabledMode = 0;
    static constexpr uint8_t kBipedMode = 1;
    static constexpr uint8_t kStopGait = 0;
    static constexpr uint8_t kDisabledGait = 53;
    static constexpr uint8_t kLimbsResetGait = 29;
    static constexpr uint8_t kTurnSideGait = 52;
    static constexpr uint8_t kForwardGetUpGait = 10;
    static constexpr uint8_t kBackwardGetUpGait = 15;

    bool recoveryInProgress() const {
        return phase_ == Phase::RecoveryPending || phase_ == Phase::Recovering;
    }
    bool imuFresh(Clock::time_point now) const {
        return imu_at_ != Clock::time_point{} && now - imu_at_ < kImuTimeout;
    }
    bool disabled(Clock::time_point now) const {
        return disabled_state_ && now - last_state_ < kControlTimeout;
    }
    bool recoveryGait(const Motion& msg) const {
        return msg.control_mode == kDisabledMode &&
            (msg.gait_type == kLimbsResetGait || msg.gait_type == kTurnSideGait ||
             msg.gait_type == kForwardGetUpGait || msg.gait_type == kBackwardGetUpGait);
    }
    void torqueOff() {
        Torque off;
        // First byte closes torque; the second clears all motor-enable group bits.
        off.data = {kMotorOff, kNoMotorGroupsEnabled};
        torque_->publish(off);
        off_at_ = Clock::now();
    }
    void fault(const char* reason) {
        if (phase_ == Phase::FaultLatched) return;
        phase_ = Phase::FaultLatched;
        token_ = 0;
        recovery_enabled_ = false;
        fault_at_ = Clock::now();
        staged_enable_.reset();
        // Clear ownership before publishing. The fault path never requests biped hold.
        torqueOff();
        lease(0);
        setHold(true);
        baseline(true);
        requestMode(kMotorOff);
        mode_at_ = Clock::now();
        RCLCPP_ERROR(node_->get_logger(), "walk fault latched: %s", reason);
    }
    void primaryTorque(const Torque& msg) {
        if (msg.data.empty() || msg.data.size() > 2) return;
        if (phase_ == Phase::FaultLatched) return;
        if (owned() && msg.data.front() == kMotorOff) {
            fault("primary requested motor off");
            return;
        }
        if (phase_ == Phase::RecoveryPending) {
            // The mainline publishes state more slowly than its initial torque burst.
            // Buffer only an enable received after the explicit recovery request.
            if (msg.data.size() == 2 && msg.data.front() == kMotorOn) staged_enable_ = msg;
            else staged_enable_.reset();
            return;
        }
        if (phase_ == Phase::Recovering) {
            // The 0/53 -> 0/29 transition can report limbs reset before the last
            // disabled-mode torque frame. Keep torque off until the first enable.
            if (msg.data.front() == kMotorOff) {
                if (recovery_enabled_) fault("primary interrupted get-up");
                return;
            }
            if (msg.data.size() != 2 || msg.data.front() != kMotorOn) return;
            if (!recovery_enabled_) {
                const auto now = Clock::now();
                if (!imuFresh(now) || now - last_state_ >= kControlTimeout ||
                    now - recovery_at_ >= kRecoveryStartTimeout) {
                    fault("get-up enable arrived after safety deadline");
                    return;
                }
                recovery_enabled_ = true;
            }
        }
        torque_->publish(msg);
    }
    void feedback(const Motion& msg) {
        last_state_ = Clock::now();
        vehicle_ = msg.control_mode == 2;
        safe_ = msg.control_mode == kBipedMode && msg.gait_type == kStopGait && !msg.var_reserve_1;
        disabled_state_ = msg.control_mode == kDisabledMode && msg.gait_type == kDisabledGait;
        if (owned() && !safe_) {
            fault("primary left biped standby");
        } else if (phase_ == Phase::RecoveryPending && recoveryGait(msg) && active_ &&
                   last_state_ - recovery_at_ < kRecoveryStartTimeout && imuFresh(last_state_)) {
            phase_ = Phase::Recovering;
            if (staged_enable_) {
                torque_->publish(*staged_enable_);
                recovery_enabled_ = true;
            }
            staged_enable_.reset();
        } else if (phase_ == Phase::Recovering && !recoveryGait(msg)) {
            if (safe_ && recovery_enabled_) {
                phase_ = Phase::Idle;
                walk_held_ = true;
                setHold(false);
            } else {
                fault("primary aborted get-up");
            }
        }
    }
    void sendGetUp(Clock::time_point now) {
        // Do not leak other held buttons or axes to the primary during recovery.
        Joy request;
        request.axes.resize(8, 0.f);
        request.buttons.resize(11, 0);
        request.buttons[4] = request.buttons[7] = 1; // LB + Start
        primary_joy_->publish(request);
        getup_at_ = now;
    }
    bool owned() const { return phase_ == Phase::Walking || phase_ == Phase::Settling; }
    void baseline(bool on) { Bool b; b.data = on; base_->publish(b); last_request_ = Clock::now(); }
    void lease(uint64_t id) { Lease l; l.data = id; lease_->publish(l); }
    bool safe() const {
        if (!safe_ || Clock::now() - last_state_ > 450ms) return false;
        std::error_code error;
        return !std::filesystem::exists(kKpPending, error) && !error;
    }

    bool hardwareReceives(const char* topic, const char* type, rmw_qos_reliability_policy_t reliability) const {
        const auto peers = graph_->get_subscriptions_info_by_topic(topic);
        return std::any_of(peers.begin(), peers.end(), [&](const auto& ep) {
            const auto& qos = ep.qos_profile().get_rmw_qos_profile();
            return ep.node_namespace() == "/" && ep.node_name() == "hardware" && ep.topic_type() == type &&
                   qos.reliability == reliability && qos.durability == RMW_QOS_POLICY_DURABILITY_VOLATILE;
        });
    }
    bool wiringReady() const {
        return selected_->get_subscription_count() > 0 &&
               graph_->count_publishers("/ControlMotorAngles_topic") == 1 &&
               torque_->get_subscription_count() > 0 &&
               graph_->count_publishers("/ControlEnableMotor_topic") == 1 &&
               graph_->count_publishers("/walk_policy/primary_torque") == 1 &&
               graph_->count_publishers("/walk_policy/primary_angles") == 1 &&
               graph_->count_publishers("/walk_policy/primary_joy") == 1 &&
               graph_->count_publishers("/joy_filter_bt") == 1 &&
               hardwareReceives("/ControlMotorAngles_topic", "std_msgs/msg/Float32MultiArray",
                                RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT) &&
               hardwareReceives("/ControlEnableMotor_topic", "std_msgs/msg/UInt8MultiArray",
                                RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    }
    void requestMode(uint8_t mode) {
        Mode request;
        request.data = mode;
        mode_request_->publish(request);
    }
    void requestHold() { requestMode(kBipedHold); }
    void setHold(bool on) { Bool hold; hold.data = on; hold_->publish(hold); }
    void beginSettle() {
        if (phase_ != Phase::Walking) return;
        phase_ = Phase::Settling;
        settle_since_ = Clock::now();
        settle_stable_ = {};
        setHold(true);
    }
    void finishExit() {
        if (phase_ != Phase::Settling) return;
        phase_ = Phase::Returning;
        token_ = 0;
        lease(0);
        setHold(false);
        baseline(true);
        requestHold();
    }
    void acknowledge(bool active) {
        active_ = active;
        if (phase_ == Phase::Idle && !active) {
            phase_ = Phase::Returning;
            baseline(true);
        } else if (phase_ == Phase::Releasing && !active && safe()) {
            phase_ = Phase::Walking;
            last_target_ = Clock::now();
            lease(token_);
            setHold(false);
        } else if ((owned() || recoveryInProgress()) && active != recoveryInProgress()) {
            fault("unexpected baseline ownership");
        } else if (phase_ == Phase::Returning && active) {
            phase_ = Phase::Idle;
        }
    }
    void joy(const Joy& in) {
        // The primary indexes all eight axes and eleven buttons unconditionally.
        if (in.axes.size() < 8 || in.buttons.size() < 11 ||
            !std::all_of(in.axes.begin(), in.axes.end(), [](float v) { return std::isfinite(v); })) {
            return;
        }
        const auto now = Clock::now();
        const bool off = in.buttons[0] && !in.buttons[4] && !in.buttons[5];
        const bool getup = in.buttons[4] && in.buttons[7] && !in.buttons[5];
        const bool getup_edge = getup && !getup_held_;
        getup_held_ = getup;
        if (off && (phase_ == Phase::Releasing || owned() || recoveryInProgress())) {
            fault("operator motor off");
            return;
        }
        if (phase_ == Phase::FaultLatched) {
            if (getup_edge && active_ && disabled(now) && last_state_ > fault_at_ && imuFresh(now) && wiringReady()) {
                phase_ = Phase::RecoveryPending;
                recovery_at_ = now;
                sendGetUp(now);
            }
            return;
        }
        if (recoveryInProgress()) return;
        const bool walk = in.buttons[4] && in.buttons[3] && !in.buttons[5];
        const bool edge = walk && !walk_held_;
        const bool exit_edge = in.buttons[2] && !exit_held_;
        walk_held_ = walk;
        exit_held_ = in.buttons[2];
        if (exit_edge) {
            beginSettle();
        } else if (edge && phase_ == Phase::Idle && active_ && safe() &&
                   imuFresh(now) && now - available_ < 350ms &&
                   std::abs(in.axes[0]) <= .02f && std::abs(in.axes[1]) <= .02f &&
                   std::abs(in.axes[3]) <= .02f && wiringReady()) {
            do { token_ = random_(); } while (token_ == 0);
            phase_ = Phase::Releasing;
            baseline(false);
        }
        Joy primary = in;
        if (owned()) primary.buttons[2] = 0;
        // Reserve the walking axes and chord in biped mode. All recovery buttons
        // and vehicle commands still reach the primary via its original input.
        if (!vehicle_ || Clock::now() - last_state_ > 450ms || phase_ != Phase::Idle) {
            primary.axes[0] = primary.axes[1] = primary.axes[3] = 0;
            if (walk) primary.buttons[3] = 0;
        }
        primary_joy_->publish(primary);
    }
    void candidate(const Angles& msg) {
        if (!owned() || active_ || msg.layout.dim.size() != 1) return;
        const auto& label = msg.layout.dim.front().label;
        const auto sep = label.find(':');
        if (sep == std::string::npos) return;
        uint64_t token{}, stamp{};
        const char* begin = label.data();
        const char* end = begin + label.size();
        auto id = std::from_chars(begin, begin + sep, token);
        auto ts = std::from_chars(begin + sep + 1, end, stamp);
        if (id.ec != std::errc{} || id.ptr != begin + sep || token != token_) return;
        const auto now = Clock::now();
        const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            now.time_since_epoch()).count());
        if (ts.ec != std::errc{} || ts.ptr != end || stamp > ns || ns - stamp > 100000000 ||
            msg.data.size() != 20 ||
            !std::all_of(msg.data.begin(), msg.data.end(), [](float v) { return std::isfinite(v); })) {
            return;
        }
        if (!safe() || !imuFresh(now) || now - last_target_ >= kTargetTimeout) {
            fault("candidate after safety deadline");
            return;
        }
        last_target_ = now;
        // Keep the session label for receiver-side identification. The motor
        // message's data array is unchanged.
        selected_->publish(msg);
    }
    void tick() {
        const auto now = Clock::now();
        if (owned()) {
            if (!safe() || !imuFresh(now) || now - last_target_ >= kTargetTimeout) {
                fault("control, IMU or candidate timeout");
                return;
            }
            if (phase_ == Phase::Settling && now - settle_since_ >= kSettlingTimeout) {
                fault("settling timeout");
                return;
            }
            lease(token_);
            if (phase_ == Phase::Settling) {
                const bool fresh_target = last_target_ != Clock::time_point{} && now - last_target_ < 150ms;
                const bool still = imu_at_ != Clock::time_point{} && now - imu_at_ < 200ms &&
                    std::abs(roll_) < 0.12 && std::abs(pitch_) < 0.12 &&
                    std::abs(gyro_x_) < 0.25 && std::abs(gyro_y_) < 0.25 &&
                    now - settle_since_ >= 1500ms && fresh_target;
                if (!still) settle_stable_ = {};
                else if (settle_stable_ == Clock::time_point{}) settle_stable_ = now;
                else if (now - settle_stable_ >= 1s) finishExit();
            }
        } else if (phase_ == Phase::FaultLatched) {
            if (now - off_at_ >= 100ms) torqueOff();
            if (!active_ && now - last_request_ >= 200ms) baseline(true);
            if (!disabled(now) && now - mode_at_ >= 250ms) {
                requestMode(kMotorOff);
                mode_at_ = now;
            }
        } else if (phase_ == Phase::RecoveryPending) {
            if (!imuFresh(now) || now - last_state_ >= kControlTimeout ||
                now - recovery_at_ >= kRecoveryStartTimeout) {
                fault("primary did not acknowledge get-up");
            } else if (disabled(now) && now - getup_at_ >= 150ms) {
                sendGetUp(now);
            }
        } else if (phase_ == Phase::Recovering) {
            if (!recovery_enabled_ && now - recovery_at_ >= kRecoveryStartTimeout) {
                fault("primary did not enable get-up");
            } else if (!imuFresh(now) || now - last_state_ >= kControlTimeout ||
                now - recovery_at_ >= kRecoveryTimeout)
                fault("get-up feedback timeout");
        } else if (phase_ == Phase::Releasing && (!safe() || now - last_request_ > 500ms)) {
            phase_ = Phase::Returning;
            token_ = 0;
            lease(0);
            baseline(true);
        } else if (phase_ == Phase::Returning && now - last_request_ >= 200ms) {
            baseline(true);
        }
    }
    Phase phase_ = Phase::Idle;
    bool active_ = false, vehicle_ = false, safe_ = false, walk_held_ = true, exit_held_ = false;
    bool disabled_state_ = false, getup_held_ = true, recovery_enabled_ = false;
    std::optional<Torque> staged_enable_;
    Clock::time_point off_at_{}, mode_at_{}, getup_at_{}, recovery_at_{}, fault_at_{};
    std::mt19937_64 random_{std::random_device{}()};
    uint64_t token_ = 0;
    double roll_ = 0, pitch_ = 0, gyro_x_ = 0, gyro_y_ = 0;
    Clock::time_point last_state_{}, available_{}, last_request_{}, last_target_{};
    Clock::time_point imu_at_{}, settle_since_{}, settle_stable_{};
    rclcpp::Node::SharedPtr node_, graph_;
    rclcpp::Publisher<Bool>::SharedPtr base_;
    rclcpp::Publisher<Lease>::SharedPtr lease_;
    rclcpp::Publisher<Angles>::SharedPtr selected_;
    rclcpp::Publisher<Joy>::SharedPtr primary_joy_;
    rclcpp::Publisher<Mode>::SharedPtr mode_request_;
    rclcpp::Publisher<Torque>::SharedPtr torque_;
    rclcpp::Publisher<Bool>::SharedPtr hold_;
    rclcpp::TimerBase::SharedPtr tick_;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> inputs_;
};
}  // namespace walking

extern "C" joyin::PluginBase* create_instance__walk_policy(const nlohmann::json& cfg, void* logger) {
    const auto& c = cfg.contains("biz_config") ? cfg.at("biz_config") : cfg;
    const auto role = c.at("role").get<std::string>();
    if (role == "handoff") return new walking::Handoff(c, logger);
    if (role == "worker") return new walking::Worker(cfg, logger);
    throw std::invalid_argument("unknown walk policy role: " + role);
}

extern "C" void delete_instance__walk_policy(joyin::PluginBase* plugin) { delete plugin; }
