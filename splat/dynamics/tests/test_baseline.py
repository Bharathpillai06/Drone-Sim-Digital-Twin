"""End-to-end checks for the published orbit and known dynamics defects."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

DYNAMICS = Path(__file__).resolve().parents[1]
ROOT = DYNAMICS.parents[1]
sys.path.insert(0, str(DYNAMICS))
import scenario  # noqa: E402
from world import World  # noqa: E402


def orbit(output, fps):
    command = [
        sys.executable,
        "splat/dynamics/run.py",
        "--scene",
        "tuttle-park-1110",
        "--scenario",
        "splat/dynamics/scenarios/tuttle1110_crossing.json",
        "--mission",
        "orbit",
        "--orbit-center",
        "-8",
        "1",
        "--orbit-radius",
        "10",
        "--height",
        "12",
        "--gimbal-pitch",
        "-45",
        "--fps",
        str(fps),
        "--out",
        str(output),
        "--no-plot",
    ]
    # The published GPS start equals the origin. The survey box is unused for orbits.
    subprocess.run(command, cwd=ROOT, check=True, timeout=60)
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_orbit_artifacts_agree(tmp_path):
    summary = orbit(tmp_path, 10)
    flight = summary["flight"]
    assert flight["reached"]
    assert flight["mean_radius_err_m"] < 0.2
    log = records(tmp_path / "drone_log.csv")
    assert float(log[-1]["t"]) == pytest.approx(flight["sim_time_s"], abs=0.01)
    detections = records(tmp_path / "detections.csv")
    trajectory = records(tmp_path / "trajectory.csv")
    assert [(r["t"], r["object"]) for r in detections] == [
        (r["t"], r["object"]) for r in trajectory
    ]
    assert (
        set(summary["objects"])
        == {r["object"] for r in detections}
        == {"deer1", "person1", "dog1"}
    )
    for name, stats in summary["objects"].items():
        rows = [r for r in detections if r["object"] == name]
        hits = sum(r["detected"] == "True" for r in rows)
        assert 0 < hits < len(rows)
        assert stats["frames_alive"] == len(rows) == sum(stats["reasons"].values())
        assert stats["frames_detected"] == hits == stats["reasons"]["visible"]
        assert stats["detected_pct"] == round(100 * hits / len(rows), 1)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Frame interval rounds to three ticks"
)
def test_30_fps_sample_count(tmp_path):
    summary = orbit(tmp_path, 30)
    expected = summary["flight"]["sim_time_s"] * 30
    actual = summary["objects"]["person1"]["frames_alive"]
    assert abs(actual - expected) <= 1


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="Default car capsule has coincident endpoints",
)
def test_default_car_spawns():
    world = World(scenario.load({"objects": [{"id": "car", "kind": "car"}]}))
    world.step_to(0.1)
    assert world.poses()["car"]["alive"]


def crossing_x(with_bystander):
    objects = [
        {
            "id": "walker",
            "spawn": {"pos": [-3, 0]},
            "motion": {"type": "linear", "heading_deg": 90, "speed": 1},
        }
    ]
    if with_bystander:
        objects.append({"id": "bystander", "despawn_t": 1})
    world = World(scenario.load({"objects": objects}))
    world.step_to(5)
    return world.poses()["walker"]["x"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Inactive bodies still collide"
)
def test_despawn_removes_contact():
    assert crossing_x(True) == pytest.approx(crossing_x(False), abs=0.01)
