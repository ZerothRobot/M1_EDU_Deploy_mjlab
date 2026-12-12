#include "m1_policy.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: m1_example MODEL_PROFILE.json\n");
        return 2;
    }
    m1_policy_input input = {0};
    input.body_gravity[2] = -1.0;
    m1_policy *policy = m1_policy_create(M1_POLICY_ABI_VERSION, sizeof(input), argv[1]);
    if (!policy) return 1;
    double target[18];
    int status = m1_policy_step(policy, &input, target);
    if (status >= 0) printf("status=%d joint[0]=%.6f rad\n", status, target[0]);
    m1_policy_destroy(policy);
    return status < 0;
}
