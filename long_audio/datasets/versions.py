# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Data-prep and evaluation presets of the two releases.

``v1`` reproduces Logbook (choi2026logbook); ``v2`` reproduces Skimming for Extremely Long-form Audio. Every script that
depends on the version takes ``--version {v1,v2}`` (default ``v1``) and reads its defaults from here; the
individual flags still override them.

=========================  ==============================  ===================================
setting                    v1 (Logbook)                    v2 (Skimming)
=========================  ==============================  ===================================
annotation / fact model    OLMo-2-1124-7B-SFT              OLMo-3-7B-Instruct
Ego4D universities         eval universities only          all; non-eval ones go to train
EgoLife CLEAN prompt       keeps people's names            names -> "another person"
EgoLife AFG max tokens     128                             768
EgoLife summarize stage    no                              yes (scripts/data/egolife/summarize.py)
public manifests           manifest.public.json            manifest.v2.public.json
model output timestamps    whole minutes (``MM``)          seconds (``MM:SS``)
=========================  ==============================  ===================================
"""

from __future__ import annotations

VERSIONS = ("v1", "v2")
DEFAULT_VERSION = "v1"

PRESETS: dict[str, dict] = {
    "v1": {
        "name": "Logbook",
        "annotation_model": "allenai/OLMo-2-1124-7B-SFT",
        "fact_model": "allenai/OLMo-2-1124-7B-SFT",
        "ego4d_drop_non_eval_universities": True,
        "egolife_clean_prompt": "v1",  # keeps proper names
        "egolife_afg_max_tokens": 128,
        "egolife_summarize": False,
        "public_manifest": "manifest.public.json",
        "time_unit": "minute",
    },
    "v2": {
        "name": "Skimming",
        "annotation_model": "allenai/Olmo-3-7B-Instruct",
        "fact_model": "allenai/Olmo-3-7B-Instruct",
        "ego4d_drop_non_eval_universities": False,
        "egolife_clean_prompt": "v2",  # strips proper names of other people
        "egolife_afg_max_tokens": 768,
        "egolife_summarize": True,
        "public_manifest": "manifest.v2.public.json",
        "time_unit": "second",
    },
}


def preset(version: str) -> dict:
    """The preset of ``version`` ("v1" or "v2")."""
    if version not in PRESETS:
        raise ValueError(f"unknown version {version!r}; expected one of {VERSIONS}")
    return PRESETS[version]


def add_version_arg(parser) -> None:
    """Add the shared ``--version`` flag to an argparse parser."""
    parser.add_argument("--version", choices=VERSIONS, default=DEFAULT_VERSION,
                        help="Data / evaluation preset: v1 = Logbook, v2 = Skimming (long_audio/datasets/versions.py). "
                             "Individual flags override the preset's defaults.")
