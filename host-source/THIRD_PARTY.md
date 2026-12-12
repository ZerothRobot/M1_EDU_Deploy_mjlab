# Third-Party Dependencies

Original Mini contributions use the scoped MIT grant in [LICENSE](LICENSE).
Platform names and loader identifiers are retained where required for ABI or
file-path compatibility.

- **ONNX Runtime:** external CPU SDK, locally validated with 1.26.0. Its original
  license accompanies every packaged runtime. Headers and binaries must match;
  the public source export does not bundle the SDK.
- **nlohmann/json:** external dependency, MIT; preserve its copyright and license.
  Plugin builds use the platform SDK's JSON ABI. Host builds use the explicitly
  supplied compatible headers.
- **Eigen / OpenSSL:** system dependencies with their own
  licenses. They are not vendored in the public source export.
- **ROS 2 / JOYIN platform SDK:** external build/runtime interfaces, obtained
  separately from their providers. SDKs are not included in source exports.

Policy checkpoints, normalization data, actuator identification/modeling,
measured calibration and historical build artifacts are outside the public
source export. Redistribution of a selected model is a separate decision.
