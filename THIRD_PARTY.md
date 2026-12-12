# Third-party dependencies and notices

The policy library and its deployment tools are licensed under GPL-2.0-or-later. Copyright (C) 2026 Suzhou JoyIn Technology Co., Ltd. / 苏州乐享智能科技有限公司.

This distribution also includes the reference 14999 ONNX export and the separate host binary and source. The policy-library license is not a license grant for the reference weights, JOYIN SDK, firmware or material outside the scope of the [host license](host-source/LICENSE). The platform SDK, stock firmware, original training checkpoints and robot-specific calibration are not included. Confirm the applicable redistribution terms for the host and model before public distribution.

## Dependencies

The policy library uses ONNX Runtime CPU, OpenSSL libcrypto and nlohmann/json.
The export tools use PyTorch, ONNX, NumPy and PyYAML. These dependencies are
obtained separately and keep their own licenses.

The documented build links to OpenSSL 3 libcrypto, which is Apache-2.0.
Apache-2.0 is compatible with GPL-3.0 and not with GPL-2.0-only. This
project is GPL-2.0-or-later, so a build linked with OpenSSL 3 is conveyed
under GPL-3.0-or-later. Keep the upstream OpenSSL license and notice files
with any redistributed OpenSSL. See [GPLv3](licenses/GPL-3.0.txt).

## Prior MIT notice

The following notice is retained for material previously made available
under the scoped MIT grant. It does not extend that grant to new material
in this release.

MIT License

Copyright (C) 2026 Suzhou JoyIn Technology Co., Ltd. Copyright (C) 2026 苏州乐享智能科技有限公司

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
