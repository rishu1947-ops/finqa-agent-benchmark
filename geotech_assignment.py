import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. Input Parameters
# ==========================================
H = 5.0             # Wall height (m)
gamma = 17.5        # Soil unit weight (kN/m3)
phi_deg = 30.0      # Effective friction angle (degrees)
delta_deg = 20.0    # Soil-wall friction angle (degrees)
alpha_deg = 10.0    # Backfill inclination (degrees)
beta_deg = 90.0     # Wall inclination (90 degrees = vertical)

# ==========================================
# 2. General Wedge Theory Function
# ==========================================
def calculate_wedge(theta_deg, H, gamma, phi_deg, delta_deg, alpha_deg):
    """
    Calculates the Numerator, Denominator, and Active Force (Pa) 
    for a given trial failure angle (theta) based on force equilibrium.
    """
    # Convert angles to radians for numpy calculations
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    delta = np.radians(delta_deg)
    alpha = np.radians(alpha_deg)
    
    # 1. Weight Constant Term (from geometry: W = 0.5 * gamma * Area)
    # The term 215.427 in your image comes from: 0.5 * H^2 * gamma * sin(90 + alpha)
    # sin(90 + 10) = sin(100). 
    W_constant = 0.5 * (H**2) * gamma * np.sin(np.radians(90 + alpha_deg))
    
    # 2. Numerator Term: cos(theta) * sin(theta - phi)
    numerator = np.cos(theta) * np.sin(theta - phi)
    
    # 3. Denominator Term: sin(theta - alpha) * sin(180 - (90-delta) - (theta-phi))
    # Simplified angle for the force triangle (angle opposite to W): 90 + delta + phi - theta
    force_triangle_angle = np.radians(90 + delta_deg + phi_deg - theta_deg)
    denominator = np.sin(theta - alpha) * np.sin(force_triangle_angle)
    
    # 4. Calculate Pa
    Pa = W_constant * (numerator / denominator)
    
    return numerator, denominator, Pa

# ==========================================
# 3. Replicate the Iteration Table
# ==========================================
trial_angles = [45, 50, 51, 52, 53, 54, 55, 60]
results = []

for theta in trial_angles:
    num, den, pa = calculate_wedge(theta, H, gamma, phi_deg, delta_deg, alpha_deg)
    results.append({
        'Trial Angle θ (°)': theta,
        'Numerator term': num,
        'Denominator term': den,
        'Pa (kN/m)': pa
    })

# Create a DataFrame and format it to match the image exactly
df = pd.DataFrame(results)
pd.options.display.float_format = '{:.4f}'.format # Format to 4 decimal places
df['Pa (kN/m)'] = df['Pa (kN/m)'].map('{:.2f}'.format) # Format Pa to 2 decimal places

print("--- Iteration Table ---")
print(df.to_string(index=False))
print("-" * 60)

# ==========================================
# 4. Find the Exact Critical Solution
# ==========================================
# Create a fine array of angles from 35 to 70 degrees
theta_fine = np.linspace(35, 70, 1000)
Pa_array = np.zeros_like(theta_fine)

for i, th in enumerate(theta_fine):
    _, _, Pa_array[i] = calculate_wedge(th, H, gamma, phi_deg, delta_deg, alpha_deg)

# Find the maximum Pa and corresponding critical angle
max_idx = np.argmax(Pa_array)
critical_theta = theta_fine[max_idx]
max_Pa = Pa_array[max_idx]

print(f"\nCritical failure angle θ = {critical_theta:.2f}°")
print(f"Maximum Active Earth Thrust Pa = {max_Pa:.2f} kN/m")

# ==========================================
# 5. Plotting the Results
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(theta_fine, Pa_array, label='Trial Wedge Curve', color='#1f77b4', linewidth=2)
plt.axvline(x=critical_theta, color='red', linestyle='--', label=f'Critical θ = {critical_theta:.1f}°')
plt.plot(critical_theta, max_Pa, 'ro', markersize=8)

# Annotate the maximum point
plt.annotate(f'Max Pa = {max_Pa:.2f} kN/m', 
             xy=(critical_theta, max_Pa), 
             xytext=(critical_theta + 2, max_Pa - 2),
             arrowprops=dict(facecolor='black', arrowstyle='->'),
             fontsize=10)

plt.title('Trial Wedge Method: Active Earth Thrust ($P_a$) vs. Failure Angle ($\\theta$)', fontsize=12)
plt.xlabel('Trial Failure Angle, $\\theta$ (degrees)', fontsize=11)
plt.ylabel('Active Earth Thrust, $P_a$ (kN/m)', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()