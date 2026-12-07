# extract_time below is copied from TimeLens, timelens/utils.py (https://github.com/TencentARC/TimeLens), via
# gpu_kit/eval_adapter.py of the Mind the Floor code, so that free-text answers are parsed exactly as in the
# TimeLens evaluation harness, quirks included. Its file header reads:
#
#   Copyright (c) 2025 Jun Zhang. Licensed under the BSD-3-Clause License.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
# following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
#    disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
#    following disclaimer in the documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
#    products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import re


def extract_time(paragraph):
    """Verbatim from TimeLens timelens/utils.py (BSD-3-Clause, (c) 2025 Jun Zhang), so adapter models are
    parsed exactly like harness models, quirks included (e.g. "2.5s - 3.5s" -> (2, 3))."""
    paragraph = paragraph.lower()
    timestamps = []
    time_regex = re.compile(r"\b(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)\b")
    time_matches = re.findall(time_regex, paragraph)
    time_matches = time_matches[: len(time_matches) // 2 * 2]
    if time_matches:
        time_matches_converted = []
        for t in time_matches:
            parts = t.split(":")
            if len(parts) == 3:
                h, m = map(int, parts[:2])
                time_in_sec = h * 3600 + m * 60 + float(parts[2])
            elif len(parts) == 2:
                time_in_sec = int(parts[0]) * 60 + float(parts[1])
            time_matches_converted.append(float(time_in_sec))
        timestamps = [(time_matches_converted[i], time_matches_converted[i + 1])
                      for i in range(0, len(time_matches_converted), 2)]
    if len(timestamps) == 0:
        for time_pattern in [r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", r"(\d+\.?\d*)\s+to\s+(\d+\.?\d*)"]:
            time_matches = re.findall(time_pattern, paragraph)
            if time_matches:
                timestamps = [(float(start), float(end)) for start, end in time_matches]
                break
    if len(timestamps) == 0:
        time_matches = re.findall(re.compile(r"\b(\d+\.\d+|\d+)\b"), paragraph)
        time_matches = time_matches[: len(time_matches) // 2 * 2]
        timestamps = [(float(time_matches[i]), float(time_matches[i + 1])) for i in range(0, len(time_matches), 2)]
    return [list(t) for t in timestamps]
