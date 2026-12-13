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

[profile.capped]
duration = 30
frames = 100

[profile.both]
runner = "pyocd"
runner-target = "rp2350"
input = "rec.ndjson.gz"
"""

DUMP = ["dump", "-e", "zephyr.elf", "--profile", "both"]

RECORD = ["record", *PROBE, "-o", "out.ndjson.gz", "--profile", "capped"]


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


def test_a_profile_giving_both_sources_makes_dump_ask_for_one(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(DUMP)
    assert "-i or -r" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("typed", "source", "unused"),
    [
        (["-i"], ("rec.ndjson.gz", None), "--runner pyocd --runner-target rp2350"),
        (["-i", "other.gz"], ("other.gz", None), "--runner pyocd --runner-target rp2350"),
        (["-r"], (None, "pyocd"), "--input rec.ndjson.gz"),
        (["-r", "jlink", "-t", "nrf"], (None, "jlink"), "--input rec.ndjson.gz"),
    ],
)
def test_a_typed_source_takes_its_side_of_the_profile_and_says_what_goes_unused(
    workspace, capsys, typed, source, unused
):
    args = cli._parse_args([*DUMP, *typed])

    assert (args.input and Path(args.input).name, args.runner) == source
    assert f"profile options not used: {unused}" in capsys.readouterr().err


def test_a_profile_alone_names_the_recording_to_replay(workspace):
    args = cli._parse_args(["replay", "-e", "zephyr.elf", "--profile", "both"])

    assert Path(args.input).name == "rec.ndjson.gz"


def test_a_source_left_empty_with_no_profile_behind_it_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli._parse_args(["dump", "-e", "zephyr.elf", "-i"])
    assert "--input was left empty, and no profile gives it" in capsys.readouterr().err


def test_a_profiles_probe_is_no_conflict_for_a_replay_only_a_typed_one_is(workspace, capsys):
    replay = ["dump", "-e", "zephyr.elf", "-i", "rec.ndjson.gz", "--profile", "probe"]

    assert cli._parse_args(replay).input == "rec.ndjson.gz"
    with pytest.raises(SystemExit):
        cli._parse_args([*replay, "-r", "pyocd"])
    assert "mutually exclusive" in capsys.readouterr().err


def test_a_refused_run_names_no_unused_profile_options(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(["dump", "-e", "zephyr.elf", "-i", "--profile", "probe"])
    err = capsys.readouterr().err
    assert "--input was left empty" in err
    assert "unused" not in err


def test_any_typed_probe_option_beside_a_recording_is_refused(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(["dump", "-e", "zephyr.elf", "-i", "rec.ndjson.gz", "--frequency", "4M"])
    assert "mutually exclusive" in capsys.readouterr().err


def test_a_profile_alone_bounds_a_recording_by_both_bounds(workspace):
    args = cli._parse_args(RECORD)

    assert (args.duration, args.frames) == (30.0, 100)


def test_a_typed_bound_keeps_the_profiles_other_bound_and_says_so(workspace):
    args = cli._parse_args([*RECORD, "--frames", "7"])

    assert (args.duration, args.frames) == (30.0, 7)
    assert cli._bounds(args) == "--duration 30 (profile) or --frames 7, the first reached"


def test_a_single_bound_is_named_without_a_first_reached(workspace):
    args = cli._parse_args(["record", *PROBE, "-o", "out.ndjson.gz", "--duration", "5"])

    assert cli._bounds(args) == "--duration 5"


def test_a_recording_with_no_bound_anywhere_is_refused(workspace, capsys):
    with pytest.raises(SystemExit):
        cli._parse_args(["record", *PROBE, "-o", "out.ndjson.gz"])
    assert "requires --duration or --frames" in capsys.readouterr().err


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

    assert (
        "Available profiles: [bench, typo, paths, probe, capped, both]." in capsys.readouterr().err
    )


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
