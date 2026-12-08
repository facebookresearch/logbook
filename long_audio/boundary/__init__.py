# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Boundary-detection utilities (MSCLAP-based novelty scoring + dynamic cadence
triggering for inference). Shared between the msclap_boundary notebook,
the per-video score dumper, and the skimming / inference consumers
(run_skim.py, scripts/selection/, run_cascade.py).
"""
