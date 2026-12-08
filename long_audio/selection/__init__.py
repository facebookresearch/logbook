# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Learned caption selection: which 10-s Stage-A captions to keep per 10-min window.

windows  -- build per-window inputs (captions + window-relative GT) from Stage-A captions.
scorer   -- skim-format prompt for a selected subset, parse + expand the output, reward.
additive -- additive reward model: ModernBERT scores per caption, fit by regression.
"""
