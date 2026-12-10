# Week 1: Forward Kinematics (2-Link Planar Robotic Arm)

## Description
This folder contains the **Forward Kinematics (FK)** implementation and reachable workspace visualization for a 2-link planar robotic arm built with Python, NumPy, and Matplotlib.

Given link lengths $L_1 = 5.0$ and $L_2 = 3.0$ and joint angles $(\theta_1, \theta_2)$, the script calculates the $(x, y)$ coordinates of the elbow and end-effector using standard 2D trigonometry:
- **Elbow Position:**
  $$x_1 = L_1 \cos(\theta_1), \quad y_1 = L_1 \sin(\theta_1)$$
- **End-Effector Position:**
  $$x_2 = x_1 + L_2 \cos(\theta_1 + \theta_2), \quad y_2 = y_1 + L_2 \sin(\theta_1 + \theta_2)$$

## Prerequisites
- Python 3.x
- `numpy`
- `matplotlib`

Install the required packages if you don't already have them:
```bash
pip install numpy matplotlib
