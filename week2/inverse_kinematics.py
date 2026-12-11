import numpy as np
import matplotlib.pyplot as plt

L1 = 5.0
L2 = 3.0


def forward_kinematics(L1, L2, theta1_deg, theta2_deg):
    """Computes base, elbow, and tip (x, y) coordinates from joint angles."""
    theta1 = np.radians(theta1_deg)
    theta2 = np.radians(theta2_deg)

    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)

    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)

    return (0.0, 0.0), (x1, y1), (x2, y2)


def inverse_kinematics(L1, L2, x, y):
    """
    Solves 2-link planar IK using the Law of Cosines.
    Returns:
      - None if target (x, y) is unreachable
      - [(theta1_down, theta2_down), (theta1_up, theta2_up)] in degrees if reachable
    """
    # 1. Law of Cosines for cos(theta2)
    cos_theta2 = (x**2 + y**2 - L1**2 - L2**2) / (2.0 * L1 * L2)

    # 2. Cleanly handle unreachable targets (outside [|L1 - L2|, L1 + L2])
    if cos_theta2 < -1.0 or cos_theta2 > 1.0:
        return None

    # Clip to [-1.0, 1.0] to prevent floating-point precision errors at exact boundaries
    cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)

    # 3. Two elbow configurations: elbow-down (+theta2) and elbow-up (-theta2)
    theta2_down = np.arccos(cos_theta2)
    theta2_up = -theta2_down

    alpha = np.arctan2(y, x)

    # Shoulder angle for elbow-down
    beta_down = np.arctan2(L2 * np.sin(theta2_down), L1 + L2 * np.cos(theta2_down))
    theta1_down = alpha - beta_down

    # Shoulder angle for elbow-up
    beta_up = np.arctan2(L2 * np.sin(theta2_up), L1 + L2 * np.cos(theta2_up))
    theta1_up = alpha - beta_up

    sol_down = (np.degrees(theta1_down), np.degrees(theta2_down))
    sol_up = (np.degrees(theta1_up), np.degrees(theta2_up))

    return [sol_down, sol_up]


# --- TESTS & FK VERIFICATION ---
test_targets = [
    (5.0, 3.0),    # Reachable (Quadrant I)
    (-4.0, 4.0),   # Reachable (Quadrant II)
    (2.0, -5.0),   # Reachable (Quadrant IV)
    (8.0, 0.0),    # Boundary case: fully extended (r = 8.0)
    (2.0, 0.0),    # Boundary case: fully folded (r = 2.0)
    (9.0, 2.0),    # Unreachable: too far (r > 8.0)
    (0.5, 0.5),    # Unreachable: inside inner blind spot (r < 2.0)
]

print(f"=== Inverse Kinematics Tests (L1={L1}, L2={L2}) ===\n")

for target in test_targets:
    tx, ty = target
    solutions = inverse_kinematics(L1, L2, tx, ty)

    if solutions is None:
        dist = np.hypot(tx, ty)
        print(f"Target {target}: UNREACHABLE (distance r = {dist:.2f}, valid range = [{abs(L1 - L2)}, {L1 + L2}])\n")
    else:
        print(f"Target {target}: REACHABLE")
        for label, (t1, t2) in zip(["Elbow-Down", "Elbow-Up  "], solutions):
            _, _, fk_tip = forward_kinematics(L1, L2, t1, t2)
            verified = np.allclose(fk_tip, target, atol=1e-6)
            print(
                f"  {label}: θ1 = {t1:7.2f}°, θ2 = {t2:7.2f}° "
                f"-> FK Tip = ({fk_tip[0]:.4f}, {fk_tip[1]:.4f}) | Verified: {verified}"
            )
        print()


# --- VISUALIZATION: Elbow-Up vs. Elbow-Down ---
plot_targets = [(5.0, 3.0), (-4.0, 4.0)]

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

for ax, (tx, ty) in zip(axes, plot_targets):
    solutions = inverse_kinematics(L1, L2, tx, ty)

    if solutions is not None:
        (t1_down, t2_down), (t1_up, t2_up) = solutions

        # FK coordinates for both solutions
        b_d, e_d, tip_d = forward_kinematics(L1, L2, t1_down, t2_down)
        b_u, e_u, tip_u = forward_kinematics(L1, L2, t1_up, t2_up)

        # Plot Elbow-Down
        ax.plot(
            [b_d[0], e_d[0], tip_d[0]],
            [b_d[1], e_d[1], tip_d[1]],
            marker="o",
            linewidth=3,
            color="royalblue",
            label=f"Elbow-Down (θ1={t1_down:.1f}°, θ2={t2_down:.1f}°)",
        )

        # Plot Elbow-Up
        ax.plot(
            [b_u[0], e_u[0], tip_u[0]],
            [b_u[1], e_u[1], tip_u[1]],
            marker="o",
            linewidth=3,
            linestyle="--",
            color="darkorange",
            label=f"Elbow-Up (θ1={t1_up:.1f}°, θ2={t2_up:.1f}°)",
        )

        # Mark target point
        ax.scatter([tx], [ty], color="crimson", s=120, zorder=5, label=f"Target ({tx}, {ty})")

    # Draw workspace boundaries for reference
    outer_circle = plt.Circle((0, 0), L1 + L2, color="gray", fill=False, linestyle=":", alpha=0.6)
    inner_circle = plt.Circle((0, 0), abs(L1 - L2), color="gray", fill=False, linestyle=":", alpha=0.6)
    ax.add_patch(outer_circle)
    ax.add_patch(inner_circle)

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title(f"IK Solutions for Target ({tx}, {ty})")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")

plt.tight_layout()
plt.savefig("ik_solutions.png", dpi=150)
plt.show()