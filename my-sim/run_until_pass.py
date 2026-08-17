"""Run the bin_pick scenario repeatedly, learning from each failure.

Usage:
    python run_until_pass.py                          # defaults: bin_pick, 10 retries
    python run_until_pass.py --scenario bin_pick --max-retries 20
    python run_until_pass.py --scenario bin_pick --queue

Each attempt is a separate Antioch scenario run visible on the dashboard.

## Adaptive correction

After each failed attempt, the script reads diagnostic results reported by the
scenario and computes joint offset corrections for the next attempt. The
diagnostics avoid relying on end-effector position APIs (which vary across
Isaac Sim images) and instead measure observable cube behavior:

1. **cube_pushed_during_descent** (cube dropped during arm descent): if
   positive, the arm went too low and physically pushed the cube. The
   correction raises the arm (decreases `j1_offset`).

2. **finger_gap_after_close** (total finger gap after gripper close): if ~0,
   the fingers closed fully without contacting anything — a total miss. The
   correction lowers the arm more (`j1_offset` up) and extends reach
   (`j3_offset` up). If > 0, fingers stopped on the cube (contact made).

3. **No lift despite contact** (fingers gripped but cube didn't rise): the grip
   was weak or the wrist angle caused a slip. The correction adjusts
   `j5_offset` for wrist angle and lowers slightly for a deeper grip.

Corrections accumulate across attempts, forming a proportional controller that
converges toward a successful grasp configuration.

Parameters are passed to the scenario via `--set` flags on each dispatch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time


def run_scenario_interactive(scenario: str, params: dict[str, float]) -> str | None:
    """Run a scenario interactively (blocks until done), return the run ID."""
    cmd = ["antioch", "scenario", "run", "--scenario", scenario]
    for key, value in params.items():
        cmd.extend(["--set", f"{key}={value:.4f}"])
    subprocess.run(cmd, check=False)
    # Fetch the most recent run for this scenario
    result = subprocess.run(
        [
            "antioch", "scenario", "list",
            "--mine", "--scenario", scenario,
            "--since", "10m", "--limit", "1", "--json",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"Failed to list runs: {result.stderr}", file=sys.stderr)
        return None
    data = json.loads(result.stdout)
    items = data.get("items", [])
    if not items:
        print("No run found after dispatch.", file=sys.stderr)
        return None
    return items[0]["id"]


def run_scenario_queued(scenario: str, params: dict[str, float]) -> str | None:
    """Queue a scenario run, return the run ID."""
    cmd = ["antioch", "scenario", "run", "--scenario", scenario, "--queue", "--json"]
    for key, value in params.items():
        cmd.extend(["--set", f"{key}={value:.4f}"])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Queue submission failed: {result.stderr}", file=sys.stderr)
        return None
    records = json.loads(result.stdout)
    if not records:
        print("No run record returned from queue.", file=sys.stderr)
        return None
    return records[0]["id"]


def wait_for_completion(run_id: str, poll_interval: float = 5.0, timeout: float = 600.0) -> dict | None:
    """Poll until the run reaches a terminal phase, return the run record."""
    start = time.time()
    while time.time() - start < timeout:
        result = subprocess.run(
            ["antioch", "scenario", "show", run_id, "--json"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"  show failed: {result.stderr.strip()}", file=sys.stderr)
            time.sleep(poll_interval)
            continue
        record = json.loads(result.stdout)
        phase = record.get("phase", "")
        if phase == "completed":
            return record
        time.sleep(poll_interval)
    print(f"  Timed out waiting for run {run_id}", file=sys.stderr)
    return None


def checks_passed(record: dict) -> bool:
    """Return True if every check in the run passed."""
    outcome = record.get("outcome", "")
    return outcome == "passed"


def compute_corrections(record: dict, current_params: dict[str, float]) -> dict[str, float]:
    """Analyze a failed run's diagnostics and compute corrected parameters.

    The SO-101 scenario reports these diagnostics:
      - cube_pushed_during_descent: how much (m) the cube dropped during the arm's
        descent. Positive = arm pushed it down (arm is too low or hitting it).
      - finger_gap_after_close: jaw joint value after closing. Negative = fully
        closed (missed cube). Near-zero or positive = jaw stopped on cube.
      - cube_z_after_descent: where the cube is when the jaw closes.
      - cube_after_lift_z: where the cube ended up after the lift phase.

    Correction strategy (proportional controller on joint offsets):
      - If cube was pushed during descent: arm went too low. Decrease j1_offset
        (raise shoulder) and decrease j5_offset (raise wrist).
      - If jaw closed fully (gap very negative) and no lift: arm missed the cube
        entirely. The jaw was either too high, too far, or not aligned.
        Increase j1_offset to lower further and adjust j3_offset to extend reach.
      - If jaw gripped (gap not fully negative) but no lift: weak grip or
        wrist angle problem. Adjust j5_offset for better wrist pitch.
    """
    results = record.get("results", {})
    new_params = dict(current_params)

    cube_pushed = results.get("cube_pushed_during_descent", 0.0)
    finger_gap = results.get("finger_gap_after_close", 0.0)
    cube_before = results.get("cube_z_after_descent")
    cube_after = results.get("cube_after_lift_z")

    lifted = False
    if cube_before is not None and cube_after is not None:
        lifted = (cube_after - cube_before) > 0.03

    current_j1 = current_params.get("j1_offset", 0.0)
    current_j3 = current_params.get("j3_offset", 0.0)
    current_j5 = current_params.get("j5_offset", 0.0)

    if lifted:
        return new_params

    if cube_pushed > 0.005:
        # Arm pushed the cube down during descent — too low
        new_params["j1_offset"] = current_j1 - 0.08
        new_params["j5_offset"] = current_j5 + 0.05
    elif finger_gap < -0.15:
        # Jaw closed fully — nothing between the jaws (total miss)
        # Lower the arm and extend reach
        new_params["j1_offset"] = current_j1 + 0.10
        new_params["j3_offset"] = current_j3 - 0.08
        new_params["j5_offset"] = current_j5 - 0.05
    else:
        # Jaw partially closed (contacted cube) but lift failed
        # Adjust wrist pitch and go slightly lower for deeper grip
        new_params["j1_offset"] = current_j1 + 0.04
        new_params["j5_offset"] = current_j5 - 0.04

    # Clamp to the parameter bounds defined in the scenario
    new_params["j1_offset"] = max(-0.5, min(0.5, new_params.get("j1_offset", 0.0)))
    new_params["j3_offset"] = max(-0.5, min(0.5, new_params.get("j3_offset", 0.0)))
    new_params["j5_offset"] = max(-0.3, min(0.3, new_params.get("j5_offset", 0.0)))

    return new_params


def print_run_summary(record: dict, attempt: int, params: dict[str, float]) -> None:
    """Print a concise summary of one run attempt."""
    run_id = record.get("id", "?")
    outcome = record.get("outcome", "unknown")
    checks = record.get("checks", [])
    results = record.get("results", {})

    print(f"\n{'='*60}")
    print(f"  Attempt {attempt} | Run: {run_id} | Outcome: {outcome}")
    print(f"{'='*60}")
    if params:
        print(f"  Params: {', '.join(f'{k}={v:.4f}' for k, v in params.items())}")
    if results:
        for k, v in results.items():
            print(f"  {k}: {v}")
    if checks:
        for c in checks:
            status = "PASS" if c.get("passed") else "FAIL"
            print(f"  [{status}] {c.get('name', '?')}")
            if c.get("detail"):
                print(f"         {c['detail']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a scenario until it passes, learning from each failure.")
    parser.add_argument("--scenario", default="bin_pick", help="Scenario name to run")
    parser.add_argument("--max-retries", type=int, default=10, help="Maximum number of attempts")
    parser.add_argument("--queue", action="store_true", help="Use queued dispatch (otherwise interactive)")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Seconds between status polls (queued mode)")
    args = parser.parse_args()

    print(f"Running scenario '{args.scenario}' until all checks pass (max {args.max_retries} attempts)")
    print(f"Mode: {'queued' if args.queue else 'interactive'}")
    print(f"Strategy: adaptive correction from run diagnostics")
    print()

    params: dict[str, float] = {"j1_offset": 0.0, "j3_offset": 0.0, "j5_offset": 0.0}

    for attempt in range(1, args.max_retries + 1):
        print(f"--- Attempt {attempt}/{args.max_retries} ---")
        print(f"  Offsets: j1={params['j1_offset']:.4f}  j3={params['j3_offset']:.4f}  j5={params['j5_offset']:.4f}")

        if args.queue:
            run_id = run_scenario_queued(args.scenario, params)
        else:
            run_id = run_scenario_interactive(args.scenario, params)

        if run_id is None:
            print("  Could not obtain a run ID. Retrying...", file=sys.stderr)
            continue

        print(f"  Run ID: {run_id}")

        if args.queue:
            print("  Waiting for completion...")
            record = wait_for_completion(run_id, poll_interval=args.poll_interval)
        else:
            result = subprocess.run(
                ["antioch", "scenario", "show", run_id, "--json"],
                capture_output=True,
                text=True,
            )
            record = json.loads(result.stdout) if result.returncode == 0 else None

        if record is None:
            print("  Could not retrieve run record. Retrying...", file=sys.stderr)
            continue

        print_run_summary(record, attempt, params)

        if checks_passed(record):
            print(f"All checks passed on attempt {attempt}!")
            print(f"Winning offsets: j1={params['j1_offset']:.4f}  j3={params['j3_offset']:.4f}  j5={params['j5_offset']:.4f}")
            sys.exit(0)

        # --- LEARN FROM FAILURE ---
        print("  Analyzing failure and computing corrections...")
        new_params = compute_corrections(record, params)
        delta = {k: new_params[k] - params.get(k, 0.0) for k in new_params}
        print(f"  Corrections: {', '.join(f'{k}={v:+.4f}' for k, v in delta.items() if abs(v) > 1e-6)}")
        if all(abs(v) < 1e-6 for v in delta.values()):
            print("  No useful correction could be derived. Applying exploratory nudge.")
            new_params["j1_offset"] = params.get("j1_offset", 0.0) + 0.05
            new_params["j5_offset"] = params.get("j5_offset", 0.0) - 0.03
        params = new_params
        print(f"  Next offsets: j1={params['j1_offset']:.4f}  j3={params['j3_offset']:.4f}  j5={params['j5_offset']:.4f}")
        print()

    print(f"\nFailed to pass after {args.max_retries} attempts.", file=sys.stderr)
    print(f"Final offsets: j1={params['j1_offset']:.4f}  j3={params['j3_offset']:.4f}  j5={params['j5_offset']:.4f}")
    sys.exit(1)


if __name__ == "__main__":
    main()
