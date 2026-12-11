import math
import re
import sys
import time

# ---------- files ----------
GCODE = r"D:\Sketch Drawing Project\Dataset\sketch.gcode"    # or pass a file: python run_gcode_sim.py boundary_test.gcode
URDF = r"D:\Robotics\URDF-of-DexArm\URDF\DexArm_fixed.urdf"
TOOL_LINK = "GripperMount"        # the link the pen tip is attached to (try "EE" or "GripperAxis")

# ---------- must match Gcode.py ----------
CENTER_X = 0.0
CENTER_Y = 300.0
Z_DOWN = 0.0
DRAW_SIZE_MM = 100.0              # only used to draw the paper outline

# ---------- placement in the simulator ----------
PAPER_SHIFT_MM = (0.0, 0.0)       # move the paper (right, forward) relative to the arm's zero pose
MIRROR_X = False                  # flip here OR in Gcode.py, not both
MIRROR_Y = False
FORWARD_OVERRIDE = None           # e.g. (0, 1) to force world +Y as "forward" instead of auto

# ---------- playback ----------
REALTIME = True                   # False = no sleeping, as fast as PyBullet can render
SPEED_MM_S = 60.0                 # pen-down speed
TRAVEL_SPEED_MM_S = 200.0         # pen-up speed
STEP_MM = 1.0                     # IK is solved every STEP_MM along each move
ERR_TOL_MM = 1.0                  # IK error above this = point is out of reach (drawn blue)
PEN_LEN_M = 0.08                  # length of the pen model

# ---------- view ----------
CAMERA_DISTANCE = 0.22            # metres from the paper (smaller = closer)
CAMERA_PITCH = -89                # -89 = straight down, -50 = angled view
CAMERA_YAW_OFFSET = 0.0           # add 180 if the drawing appears upside down on screen
ARM_ALPHA = 0.25                  # arm transparency (1 = solid) so it doesn't hide the paper
LINE_WIDTH = 4                    # thickness of the drawn trace

WORD = re.compile(r"([XYZ])\s*(-?\d+\.?\d*)", re.I)


# ---------- G-code parsing (no PyBullet needed) ----------
def parse_gcode(path):
    """Return a list of absolute machine targets (x, y, z) in mm, one per G0/G1 move."""
    x, y, z = CENTER_X, CENTER_Y, Z_DOWN + 5.0
    moves = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split(";")[0].strip()
            if not line:
                continue
            cmd = line.split()[0].upper()
            if cmd not in ("G0", "G1"):
                continue
            changed = False
            for axis, val in WORD.findall(line):
                v = float(val)
                axis = axis.upper()
                if axis == "X":
                    x = v
                elif axis == "Y":
                    y = v
                else:
                    z = v
                changed = True
            if changed:
                moves.append((x, y, z))
    return moves


def make_frame(pivot_xy, center_xy):
    """Unit vectors (right, forward) in the world XY plane."""
    if FORWARD_OVERRIDE is not None:
        fx, fy = FORWARD_OVERRIDE
    else:
        fx, fy = center_xy[0] - pivot_xy[0], center_xy[1] - pivot_xy[1]
    n = math.hypot(fx, fy)
    if n < 1e-6:
        fx, fy, n = 0.0, 1.0, 1.0
    fx, fy = fx / n, fy / n
    return (fy, -fx), (fx, fy)      # right = forward rotated by -90 degrees (Z up)


def main():
    import pybullet as p
    import pybullet_data

    path = sys.argv[1] if len(sys.argv) > 1 else GCODE
    moves = parse_gcode(path)
    if not moves:
        sys.exit(f"No G0/G1 moves found in {path}")
    print(f"{len(moves)} moves from {path}")

    p.connect(p.GUI)
    for flag in (p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                 p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    robot = p.loadURDF(URDF, useFixedBase=True)

    for link in range(-1, p.getNumJoints(robot)):          # ghost the arm
        p.changeVisualShape(robot, link, rgbaColor=[0.6, 0.6, 0.65, ARM_ALPHA])

    link_name = {i: p.getJointInfo(robot, i)[12].decode() for i in range(p.getNumJoints(robot))}
    matches = [i for i, nm in link_name.items() if nm == TOOL_LINK]
    if not matches:
        sys.exit(f"Link '{TOOL_LINK}' not found. Available: {sorted(link_name.values())[:15]} ...")
    EE = matches[0]
    movable = [i for i in range(p.getNumJoints(robot)) if p.getJointInfo(robot, i)[2] != p.JOINT_FIXED]

    # zero pose = anchor: the tool position there is the paper centre and the pen-down height
    p0 = p.getLinkState(robot, EE)[4]
    pivot = p.getLinkState(robot, movable[0])[4]          # first joint = base rotation axis
    right, fwd = make_frame((pivot[0], pivot[1]), (p0[0], p0[1]))
    sx, sy = PAPER_SHIFT_MM[0] / 1000, PAPER_SHIFT_MM[1] / 1000
    CX = p0[0] + sx * right[0] + sy * fwd[0]
    CY = p0[1] + sx * right[1] + sy * fwd[1]
    ZD = p0[2]
    print(f"paper centre (m): ({CX:.3f}, {CY:.3f}), pen-down z: {ZD:.3f}")
    print(f"forward direction in world XY: ({fwd[0]:.2f}, {fwd[1]:.2f})")

    def to_world(X, Y, Z):
        dx = (X - CENTER_X) / 1000 * (-1 if MIRROR_X else 1)
        dy = (Y - CENTER_Y) / 1000 * (-1 if MIRROR_Y else 1)
        return [CX + dx * right[0] + dy * fwd[0],
                CY + dx * right[1] + dy * fwd[1],
                ZD + (Z - Z_DOWN) / 1000]

    # camera looks down at the paper, with the arm's forward direction pointing up the screen
    yaw = math.degrees(math.atan2(-fwd[0], fwd[1])) + CAMERA_YAW_OFFSET
    p.resetDebugVisualizerCamera(CAMERA_DISTANCE, yaw, CAMERA_PITCH, [CX, CY, ZD])

    # white sheet of paper under the drawing
    h = DRAW_SIZE_MM / 2
    sheet = p.createVisualShape(p.GEOM_BOX, halfExtents=[h / 1000 + 0.005, h / 1000 + 0.005, 0.0005],
                                rgbaColor=[1, 1, 1, 1])
    p.createMultiBody(baseMass=0, baseVisualShapeIndex=sheet,
                      basePosition=[CX, CY, ZD - 0.0006],
                      baseOrientation=p.getQuaternionFromEuler([0, 0, math.atan2(right[1], right[0])]))

    # paper outline
    corners = [(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)]
    outline = [to_world(CENTER_X + a, CENTER_Y + b, Z_DOWN) for a, b in corners]
    for a, b in zip(outline, outline[1:]):
        p.addUserDebugLine(a, b, [0, 0, 0], 1)

    # visual-only pen, tip at the tool point, always vertical
    shape = p.createVisualShape(p.GEOM_CYLINDER, radius=0.003, length=PEN_LEN_M,
                                rgbaColor=[0.1, 0.1, 0.1, 1])
    pen = p.createMultiBody(baseMass=0, baseVisualShapeIndex=shape,
                            basePosition=[p0[0], p0[1], p0[2] + PEN_LEN_M / 2])

    state = {"last": None, "max_err": 0.0, "bad": 0, "steps": 0}

    def goto(pt):
        q = p.calculateInverseKinematics(robot, EE, pt, maxNumIterations=100,
                                         residualThreshold=1e-6)
        for j, a in zip(movable, q):
            p.resetJointState(robot, j, a)
        pos = p.getLinkState(robot, EE)[4]
        err_mm = math.dist(pos, pt) * 1000
        state["max_err"] = max(state["max_err"], err_mm)
        state["steps"] += 1
        if err_mm > ERR_TOL_MM:
            state["bad"] += 1
        p.resetBasePositionAndOrientation(pen, [pos[0], pos[1], pos[2] + PEN_LEN_M / 2], [0, 0, 0, 1])

        down = pt[2] <= ZD + 1e-4
        if down and state["last"] is not None:
            color = [0.9, 0.1, 0.1] if err_mm <= ERR_TOL_MM else [0.1, 0.3, 1.0]
            p.addUserDebugLine(state["last"], pos, color, LINE_WIDTH)
        state["last"] = pos if down else None

    cur = (CENTER_X, CENTER_Y, Z_DOWN)
    goto(to_world(*cur))
    next_report = 0.05
    try:
        for k, tgt in enumerate(moves):
            dist = math.dist(cur, tgt)
            n = max(1, math.ceil(dist / STEP_MM))
            both_down = cur[2] <= Z_DOWN + 1e-3 and tgt[2] <= Z_DOWN + 1e-3
            speed = SPEED_MM_S if both_down else TRAVEL_SPEED_MM_S
            for i in range(1, n + 1):
                t = i / n
                goto(to_world(*[c + (g - c) * t for c, g in zip(cur, tgt)]))
                if REALTIME:
                    time.sleep(dist / n / speed)
            cur = tgt
            if (k + 1) / len(moves) >= next_report:
                print(f"{int(next_report * 100)}%")
                next_report += 0.05
    except p.error:
        print("Window closed - stopped.")
        return

    print(f"Done. Max IK error: {state['max_err']:.2f} mm   "
          f"out-of-reach steps: {state['bad']} of {state['steps']}")
    if state["bad"]:
        print("Blue lines = the arm could not reach that spot. Lower DRAW_SIZE_MM in Vectorize.py, "
              "or change PAPER_SHIFT_MM.")
    try:
        while p.isConnected():
            time.sleep(0.1)
    except p.error:
        pass


if __name__ == "__main__":
    main()