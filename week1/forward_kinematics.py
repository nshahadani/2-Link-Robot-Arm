import numpy as np
import matplotlib.pyplot as plt

L1 = 5.0
L2 = 3.0

def forward_kinematics(L1, L2, theta1_deg, theta2_deg):
    # Convert angles from degrees to radians
    theta1 = np.radians(theta1_deg)
    theta2 = np.radians(theta2_deg)

    # Calculate the position of the first joint
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)

    # Calculate the position of the end effector (second joint)
    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)

    return (0, 0), (x1, y1), (x2, y2)


poses = [(0, 0), (30, 45), (60, -60), (120, 30), (-45, 90)]

plt.figure(figsize=(8, 8))

for t1, t2 in poses:
    base, elbow, tip = forward_kinematics(L1, L2, t1, t2)
    plt.plot([base[0], elbow[0], tip[0]], [base[1], elbow[1], tip[1]], marker='o', linewidth=3, label=f'θ1={t1}°, θ2={t2}°')


plt.axhline(0, color="gray", linewidth=0.5)
plt.axvline(0, color="gray", linewidth=0.5)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.legend()
plt.title("2-Link Planar Arm Poses")
plt.savefig("arm_poses.png", dpi=150)
plt.show()

# --- TASK 3: Reachable Workspace ---
plt.figure(figsize=(8, 8))

# 1.Generate 100 evenly spaced angles from 0 to 360 degrees for each joint
theta1_vals = np.linspace(0, 360, 100)
theta2_vals = np.linspace(0, 360, 100)

# 2.Lists to store every reachable (x, y) tip coordinate
x_tips = []
y_tips = []

# 3.Test all 100 x 100 = 10,000 angle combinations
for t1 in theta1_vals:
    for t2 in theta2_vals:
        _, _, tip = forward_kinematics(L1, L2, t1, t2)
        x_tips.append(tip[0])
        y_tips.append(tip[1])

# 4. Plot the cloud of points
plt.scatter(x_tips, y_tips, s=2, alpha=0.5, color="royalblue")

# 5. Format, save, and display
plt.axhline(0, color="gray", linewidth=0.5)
plt.axvline(0, color="gray", linewidth=0.5)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.title(f"Reachable Workspace (L1={L1}, L2={L2})")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.savefig("workspace.png", dpi=150)
plt.show()