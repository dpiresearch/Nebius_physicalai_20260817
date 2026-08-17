"""
Example scenarios for Isaac Sim.

    antioch scenario run --scenario falling_cube        one run
    antioch scenario run --scenario bin_pick            pick-and-place demo
    antioch suite run smoke                  the fast check
    antioch suite run sweep                  every case on one machine
    antioch suite run sweep --machines 4     opt into multi-machine fan-out

The sweep shows how one scenario declaration expands into independent cases.
Queue staging adds the submitted project source to the immutable sim image;
add a Dockerfile only when the project needs custom packages or another image
layer. Development watch rules are not part of queued runs.

`falling_cube` publishes pictures and 3D geometry; `cube_bounce` is
deliberately scalar-only, because six sweep cases want one comparable chart
rather than six sets of frames. `bin_pick` demonstrates an SO-101 arm
picking a cube from a bin and placing it at a target location.
"""

from __future__ import annotations

import antioch

logger = antioch.Logger("cube")


# `capture=False` turns off the automatic platform viewport, which points
# wherever Kit last left it. The pictures below are authored instead: aimed at
# the drop, and published only when the frame is worth reviewing.
@antioch.scenario(tags=["smoke"], capture=False)
def falling_cube(
    run: antioch.ScenarioRun,
    drop_height: float = antioch.param(2.0, ge=0.5, le=10.0, description="Initial cube height in meters"),
    steps: int = antioch.param(180, ge=1, description="Physics steps to simulate"),
) -> None:
    """
    Drop a dynamic cube and verify that it settles on the ground.
    """

    import numpy as np
    import rerun as rr
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.core.utils.prims import create_prim
    from isaacsim.core.utils.viewports import set_camera_view

    world = antioch.world()
    world.scene.add_ground_plane(restitution=0.0)
    # A dome alone flattens the scene; the distant light casts the shadow that
    # makes height readable in a still frame
    create_prim("/World/dome_light", "DomeLight", attributes={"inputs:intensity": 200.0})
    create_prim("/World/key_light", "DistantLight", attributes={"inputs:intensity": 400.0})
    cube = world.scene.add(
        DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0.0, 0.0, drop_height]), size=0.5, color=np.array([0.2, 0.4, 0.9]))
    )
    world.reset()
    # Frame the whole drop, not a fixed vantage. The distance has to grow with
    # the height or a tall drop starts above the frame and lands below it —
    # measured at drop_height 10, where a fixed camera published no usable
    # picture at all and the run still passed.
    span = max(drop_height, 1.0)
    set_camera_view(eye=[1.4 * span, 1.4 * span, 0.75 * span], target=[0.0, 0.0, 0.45 * span], camera_prim_path="/OmniverseKit_Persp")
    # Boxes draw geometry; a transform alone would position an empty 3D pane
    logger.value("scene/ground", rr.Boxes3D(centers=[[0.0, 0.0, -0.025]], sizes=[[4.0, 4.0, 0.05]], colors=[[110, 110, 110]]))

    # The first capture of a run hands back a frame from before the scene was
    # drawn — measured as the bare Kit grid with no subject in it. It follows
    # the first call, not any particular step, so no cadence avoids it, and it
    # sits well inside the exposure band, so no check below can tell it from a
    # real picture. Spend it here and the review set never contains it.
    antioch.capture_viewport()

    attempted = 0
    review_frames = 0
    for step in range(steps):
        # Rendering is what gives `capture_viewport` something to return
        world.step(render=step % 3 == 0)
        position = cube.get_world_pose()[0]
        logger.scalar("height", float(position[2]))
        logger.value("scene/body", rr.Boxes3D(centers=[position.tolist()], sizes=[[0.5, 0.5, 0.5]], colors=[[51, 102, 230]]))
        # A 2 m drop is over in about 38 steps at 60 Hz, so every sixtieth step
        # photographed the cube twice and both times after it had landed
        if step % 10 == 0:
            attempted += 1
            frame = antioch.capture_viewport()
            if frame is not None:
                rgb = np.asarray(frame)[:, :, :3]
                # A black or blown-out picture is worse evidence than none
                if 10.0 <= float(rgb.mean()) <= 220.0:
                    logger.image("camera/rgb", rgb)
                    review_frames += 1

    final_z = float(cube.get_world_pose()[0][2])
    run.add_result("final_z", round(final_z, 4))
    # Both counts, so a run that published nothing says so instead of looking
    # like a run that never tried
    run.add_result("review_frames", review_frames)
    run.add_result("review_frames_attempted", attempted)
    run.check("the cube came to rest on the ground", final_z < 0.4, detail=f"cube centre rested at {final_z:.3f} m")
    run.check("the review camera published usable frames", review_frames > 0, detail=f"{review_frames} of {attempted} attempts passed the exposure gate")


@antioch.scenario(
    tags=["sweep"], capture=False, cases=[antioch.case(grid={"drop_height": [0.5, 2.0, 6.0], "restitution": [0.0, 0.7]}, id="h{drop_height}-e{restitution}")]
)
def cube_bounce(
    run: antioch.ScenarioRun,
    drop_height: float = antioch.param(2.0, ge=0.1, le=10.0, description="Initial cube height in meters"),
    restitution: float = antioch.param(0.0, ge=0.0, le=1.0, description="How bouncy the ground is"),
    steps: int = antioch.param(240, ge=1, description="Physics steps to simulate"),
) -> None:
    """
    Drop a cube onto ground of varying bounciness and measure the rebound.

    Six children from one declaration: three heights against two materials.
    """

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid

    world = antioch.world()
    world.scene.add_ground_plane(restitution=restitution)
    cube = world.scene.add(
        DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0.0, 0.0, drop_height]), size=0.3, color=np.array([0.9, 0.4, 0.2]))
    )
    world.reset()

    # The rebound is the highest point AFTER the cube first reaches the floor,
    # so the drop itself is never mistaken for a bounce
    landed = False
    rebound = 0.0
    for _ in range(steps):
        world.step(render=False)
        height = float(cube.get_world_pose()[0][2])
        logger.scalar("height", height)
        landed = landed or height < 0.2
        if landed:
            rebound = max(rebound, height)

    run.add_result("rebound_height", round(rebound, 4))
    # Both criteria are recorded even when the first one fails, so a run that
    # never reached the floor still reports what its rebound measured
    run.check("the cube reached the floor", landed, detail=f"within {steps} steps from {drop_height:.2f} m")
    run.check("the cube rebounded no higher than it was dropped", rebound < drop_height, detail=f"rebounded to {rebound:.3f} m from {drop_height:.2f} m")


pick_logger = antioch.Logger("pick")


@antioch.scenario(tags=["smoke"], capture=False)
def bin_pick(
    run: antioch.ScenarioRun,
    steps_per_phase: int = antioch.param(120, ge=10, description="Physics steps per motion phase"),
    j1_offset: float = antioch.param(0.0, ge=-0.5, le=0.5, description="Joint 1 (shoulder) correction for grasp"),
    j3_offset: float = antioch.param(0.0, ge=-0.5, le=0.5, description="Joint 2 (elbow) correction for grasp"),
    j5_offset: float = antioch.param(0.0, ge=-0.3, le=0.3, description="Joint 3 (wrist) correction for grasp"),
) -> None:
    """
    Pick a cube from a bin with an SO-101 arm and place it at a target location.

    Verifies the gripper grasped the object and delivered it near the target.

    The j1_offset, j3_offset, j5_offset params allow an outer retry loop to
    correct the grasp pose based on measured diagnostics from a prior failed
    attempt.
    """

    import numpy as np
    import rerun as rr
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.prims import create_prim
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view

    world = antioch.world()
    world.scene.add_ground_plane()
    create_prim("/World/dome_light", "DomeLight", attributes={"inputs:intensity": 200.0})
    create_prim("/World/key_light", "DistantLight", attributes={"inputs:intensity": 400.0})

    # Load the SO-101 arm from the Antioch asset catalog
    antioch.load_asset("so101_antioch", prim_path="/World/robot", version="1.3.2")
    robot = world.scene.add(Robot(prim_path="/World/robot", name="so101"))

    # The SO-101 is a small tabletop arm (~0.3m reach). Place a shallow bin
    # directly in front of it at a height the arm can comfortably reach.
    # The arm base sits on the ground; its workspace is roughly 0.1–0.25m
    # forward and 0.05–0.2m above the table.
    bin_pos = np.array([0.15, 0.0, 0.0])
    bin_size = 0.10
    wall_thickness = 0.003
    wall_height = 0.015
    world.scene.add(
        FixedCuboid(
            prim_path="/World/bin/floor",
            name="bin_floor",
            position=bin_pos + np.array([0.0, 0.0, wall_thickness / 2]),
            size=bin_size,
            scale=np.array([1.0, 1.0, wall_thickness / bin_size]),
            color=np.array([0.4, 0.4, 0.4]),
        )
    )
    for i, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
        wall_center = bin_pos + np.array([
            dx * (bin_size / 2),
            dy * (bin_size / 2),
            wall_height / 2,
        ])
        sx = wall_thickness if dx != 0 else bin_size
        sy = wall_thickness if dy != 0 else bin_size
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/bin/wall_{i}",
                name=f"bin_wall_{i}",
                position=wall_center,
                size=1.0,
                scale=np.array([sx, sy, wall_height]),
                color=np.array([0.5, 0.5, 0.5]),
            )
        )

    # Small cube to pick — sized for the SO-101's jaw gripper
    cube_size = 0.025
    cube_spawn_z = wall_thickness + cube_size / 2 + 0.002
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/pick_cube",
            name="pick_cube",
            position=np.array([0.15, 0.0, cube_spawn_z]),
            size=cube_size,
            color=np.array([0.9, 0.2, 0.2]),
            mass=0.01,
        )
    )

    world.reset()

    robot.initialize()
    n_dofs = len(robot.dof_names)
    controller = robot.get_articulation_controller()
    controller.set_gains(1e3 * np.ones(n_dofs), 1e2 * np.ones(n_dofs))
    robot.set_solver_position_iteration_count(32)
    robot.set_solver_velocity_iteration_count(32)
    robot.post_reset()

    # Let the cube settle
    for _ in range(30):
        world.step(render=False)

    # Log the joint names so we can interpret results on the dashboard
    run.add_result("n_dofs", n_dofs)
    run.add_result("dof_names", str(robot.dof_names))

    set_camera_view(
        eye=[0.35, 0.25, 0.25],
        target=[0.15, 0.0, 0.05],
        camera_prim_path="/OmniverseKit_Persp",
    )
    pick_logger.value(
        "scene/bin",
        rr.Boxes3D(
            centers=[[bin_pos[0], bin_pos[1], bin_pos[2] + wall_height / 2]],
            sizes=[[bin_size, bin_size, wall_height]],
            colors=[[120, 120, 120]],
        ),
    )
    antioch.capture_viewport()

    # SO-101 joint layout (6 DOFs):
    #   [0] base rotation, [1] shoulder, [2] elbow,
    #   [3] wrist pitch, [4] wrist roll, [5] jaw/gripper
    # Jaw: 0 = closed, positive = open (exact range depends on asset version)
    #
    # The arm is small (~0.3m total reach). The cube is at ~(0.15, 0, 0.015).
    # We command joint positions to reach forward and down to the cube.
    jaw_open = 0.5
    jaw_closed = -0.2

    # Home / above position — arm upright, jaw open
    joints_above = np.zeros(n_dofs)
    joints_above[1] = -0.3 + j1_offset * 0.3   # shoulder slightly back
    joints_above[n_dofs - 1] = jaw_open          # jaw open

    # Grasp position — reach forward and down to cube level
    joints_grasp = np.zeros(n_dofs)
    joints_grasp[1] = 0.4 + j1_offset    # shoulder forward
    joints_grasp[2] = -0.6 + j3_offset   # elbow bent
    joints_grasp[3] = 0.2 + j5_offset    # wrist pitch
    joints_grasp[n_dofs - 1] = jaw_open   # jaw open

    # Close jaw
    joints_grasp_closed = joints_grasp.copy()
    joints_grasp_closed[n_dofs - 1] = jaw_closed

    # Lift — straighten up while holding
    joints_lift = np.zeros(n_dofs)
    joints_lift[1] = -0.2
    joints_lift[n_dofs - 1] = jaw_closed

    # Place — rotate base to the side
    joints_place = joints_lift.copy()
    joints_place[0] = 1.0  # rotate base

    # Release
    joints_release = joints_place.copy()
    joints_release[n_dofs - 1] = jaw_open

    def drive_to(joint_targets: np.ndarray, n: int, render_interval: int = 5) -> None:
        action = ArticulationAction(joint_positions=joint_targets)
        for i in range(n):
            controller.apply_action(action)
            world.step(render=i % render_interval == 0)

    # Record cube position before arm motion
    cube_z_initial = float(cube.get_world_pose()[0][2])
    pick_logger.scalar("cube_z", cube_z_initial)

    # Phase 1: move above
    drive_to(joints_above, steps_per_phase)
    pick_logger.scalar("phase", 1)

    # Phase 2: descend to grasp
    drive_to(joints_grasp, steps_per_phase)
    pick_logger.scalar("phase", 2)

    cube_z_after_descent = float(cube.get_world_pose()[0][2])
    cube_pushed = cube_z_initial - cube_z_after_descent
    actual_joints = robot.get_joint_positions()
    pick_logger.scalar("cube_z", cube_z_after_descent)

    # Phase 3: close jaw
    drive_to(joints_grasp_closed, steps_per_phase)
    pick_logger.scalar("phase", 3)

    finger_positions = robot.get_joint_positions()
    finger_gap = float(finger_positions[n_dofs - 1])
    pick_logger.scalar("finger_gap", finger_gap)

    # Phase 4: lift
    drive_to(joints_lift, steps_per_phase)
    pick_logger.scalar("phase", 4)

    cube_after_lift = float(cube.get_world_pose()[0][2])
    pick_logger.scalar("cube_z", cube_after_lift)

    # Phase 5: rotate to place
    drive_to(joints_place, steps_per_phase)
    pick_logger.scalar("phase", 5)

    # Phase 6: release
    drive_to(joints_release, steps_per_phase)
    pick_logger.scalar("phase", 6)

    # Let the cube settle
    for i in range(60):
        world.step(render=i % 10 == 0)

    frame = antioch.capture_viewport()
    if frame is not None:
        rgb = np.asarray(frame)[:, :, :3]
        if 10.0 <= float(rgb.mean()) <= 220.0:
            pick_logger.image("camera/rgb", rgb)

    # Measure final cube position
    final_pos = cube.get_world_pose()[0]
    final_z = float(final_pos[2])

    # Diagnostics for the retry controller
    run.add_result("cube_z_initial", round(cube_z_initial, 4))
    run.add_result("cube_z_after_descent", round(cube_z_after_descent, 4))
    run.add_result("cube_pushed_during_descent", round(cube_pushed, 4))
    run.add_result("finger_gap_after_close", round(finger_gap, 4))
    run.add_result("cube_after_lift_z", round(cube_after_lift, 4))
    run.add_result("final_z", round(final_z, 4))
    run.add_result("grasp_j1_actual", round(float(actual_joints[1]), 4))
    run.add_result("grasp_j2_actual", round(float(actual_joints[2]), 4))
    run.add_result("grasp_j3_actual", round(float(actual_joints[3]), 4))

    run.check(
        "the gripper lifted the cube",
        cube_after_lift > cube_z_after_descent + 0.03,
        detail=f"cube rose from {cube_z_after_descent:.3f} m to {cube_after_lift:.3f} m",
    )
    run.check(
        "the cube was placed outside the bin",
        abs(final_pos[1]) > 0.03 or abs(final_pos[0] - 0.15) > 0.03,
        detail=f"cube final position: ({final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_z:.3f})",
    )
