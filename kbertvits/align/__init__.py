# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Clean-room Monotonic Alignment Search (training-only; zero AGPL provenance)."""

from .aligner import Aligner, AlignerConfig
from .mas import BackendName, maximum_path, numba_available

__all__ = [
    "Aligner",
    "AlignerConfig",
    "BackendName",
    "maximum_path",
    "numba_available",
]
