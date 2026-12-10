# Copyright (c) 2026 Paulo Santos (@wkhadgar)
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from zview import cli, profile

PROBE = ["-e", "zephyr.elf", "-r", "pyocd", "-t", "rp2350"]

BENCH = """
default = "bench"

[profile.bench]
period = 0.5
usage-window = 4
frequency = "10M"

[profile.typo]
runer = "jlink"

[profile.paths]
elf-file = "build/zephyr/zephyr.elf"

[profile.probe]
runner = "pyocd"
runner-target = "rp2350"
"""


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch) -> Path:
    """A directory holding the bench zview.toml, as the current directory."""
    (tmp_path / profile.FILE_NAME).write_text(BENCH)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_profile_fills_only_the_options_left_off_the_command_line(workspace):
    args = cli._parse_args(["live", *PROBE, "--period", "0.1"])

    assert args.period == 0.1
    assert args.usage_window == 4
    assert args.frequency == 10_000_000


def test_a_profile_path_is_read_from_the_files_directory(workspace, monkeypatch):
    app = workspace / "app"
    app.mkdir()
    monkeypatch.chdir(app)

    args = cli._parse_args(["live", "-r", "pyocd", "-t", "rp2350", "--profile", "paths"])

    assert args.elf_file == str(workspace / "build" / "zephyr" / "zephyr.elf")


def test_a_profiles_probe_is_no_conflict_for_a_replay_only_a_typed_one_is(workspace, capsys):
    replay = ["dump", "-e", "zephyr.elf", "-i", "rec.ndjson.gz", "--profile", "probe"]

    assert cli._parse_args(replay).input == "rec.ndjson.gz"
    with pytest.raises(SystemExit):
        cli._parse_args([*replay, "-r", "pyocd"])
    assert "mutually exclusive" in capsys.readouterr().err


def test_a_profile_option_another_command_takes_is_skipped(workspace):
    args = cli._parse_args(["record", *PROBE, "-o", "out.ndjson.gz", "--frames", "1"])

    assert args.period == 0.5
    assert not hasattr(args, "usage_window")


def test_a_profile_option_no_command_takes_is_refused_by_its_key(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(["live", *PROBE, "--runner", "pyocd", "--profile", "typo"])

    assert "profile option 'runer'" in capsys.readouterr().err


def test_a_profile_the_file_lacks_is_refused_with_the_ones_it_has(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(["live", *PROBE, "--profile", "rig"])

    assert "Available profiles: [bench, typo, paths, probe]." in capsys.readouterr().err


def test_the_nearest_file_up_from_the_current_directory_wins(
    workspace, tmp_path_factory, monkeypatch
):
    config = tmp_path_factory.mktemp("user")
    (config / "zview").mkdir()
    (config / "zview" / profile.FILE_NAME).write_text("")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    app = workspace / "app" / "src"
    app.mkdir(parents=True)

    assert profile.find_file(app) == workspace / profile.FILE_NAME
    assert profile.find_file(tmp_path_factory.mktemp("elsewhere")) == (
        config / "zview" / profile.FILE_NAME
    )
