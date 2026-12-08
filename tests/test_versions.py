# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""The v1 (Logbook) / v2 (Skimming) presets and the shipped public manifests they point to."""

import argparse
import json
from pathlib import Path

import pytest

from long_audio.datasets.versions import DEFAULT_VERSION, VERSIONS, add_version_arg, preset

REPO = Path(__file__).resolve().parent.parent


def test_presets_differ_where_documented():
    v1, v2 = preset("v1"), preset("v2")
    assert v1["annotation_model"] == "allenai/OLMo-2-1124-7B-SFT"
    assert v2["annotation_model"] == "allenai/Olmo-3-7B-Instruct"
    assert v1["ego4d_drop_non_eval_universities"] and not v2["ego4d_drop_non_eval_universities"]
    assert not v1["egolife_summarize"] and v2["egolife_summarize"]
    assert (v1["egolife_afg_max_tokens"], v2["egolife_afg_max_tokens"]) == (128, 768)
    with pytest.raises(ValueError):
        preset("v3")


def test_version_flag_defaults_to_v1():
    p = argparse.ArgumentParser()
    add_version_arg(p)
    assert p.parse_args([]).version == DEFAULT_VERSION == "v1"
    assert p.parse_args(["--version", "v2"]).version == "v2"


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("dataset", ["ego4d", "egolife"])
def test_public_manifest_ships_for_each_version(version, dataset):
    path = REPO / "datasets" / dataset / preset(version)["public_manifest"]
    m = json.loads(path.read_text())
    assert m["videos"] and all("actions" in p for v in m["videos"] for p in v["passes"].values())
