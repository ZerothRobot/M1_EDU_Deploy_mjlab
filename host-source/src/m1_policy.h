#ifndef M1_POLICY_H
#define M1_POLICY_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define M1_POLICY_ABI_VERSION 1u
typedef struct m1_policy m1_policy;

/* Joint order, in model coordinates: left arm, left leg, right arm, right leg.
   Arm: shoulder pitch, shoulder roll, elbow roll.
   Leg: hip yaw, hip roll, hip pitch, knee pitch, ankle pitch, ankle roll. */
typedef struct {
    double position_rad[18], velocity_rad_s[18];
    double roll_pitch_yaw_rad[3], body_gyro_rad_s[3];
    double body_gravity[3]; /* Unit vector; upright is (0, 0, -1). */
    float command[3];      /* Body vx, vy (m/s), yaw rate (rad/s). */
} m1_policy_input;

enum { M1_POLICY_ERROR = -1, M1_POLICY_ENTERING = 0, M1_POLICY_WALKING = 1 };

/* Returns NULL on model or ABI mismatch. Serialize calls for each instance. */
m1_policy *m1_policy_create(uint32_t version, uint32_t input_bytes, const char *profile);
void m1_policy_reset(m1_policy *policy);
/* Call every 10 ms with fresh calibrated measurements. On error, discard the
   target and reset before starting a new session. Both nonnegative statuses
   supply 18 candidate positions in radians, in the input joint order. */
int m1_policy_step(m1_policy *policy, const m1_policy_input *input, double target_rad[18]);
void m1_policy_destroy(m1_policy *policy);

#ifdef __cplusplus
}
#endif
#endif
