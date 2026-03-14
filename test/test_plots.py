import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

print("Starting plot test...")

# Create plots directory
plots_dir = 'eda/plots'
os.makedirs(plots_dir, exist_ok=True)
print(f"Plots directory: {plots_dir}")
print(f"Directory exists: {os.path.exists(plots_dir)}")

# Create a simple test plot
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([1, 2, 3, 4, 5], [2, 5, 3, 8, 4], 'b-', linewidth=2, marker='o')
ax.set_title('Test Plot for Insurance Data', fontsize=16)
ax.set_xlabel('X Values', fontsize=12)
ax.set_ylabel('Y Values', fontsize=12)
ax.grid(True, alpha=0.3)

# Save the plot
save_path = os.path.join(plots_dir, 'test_plot.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Plot saved to: {save_path}")
print(f"File exists: {os.path.exists(save_path)}")

if os.path.exists(save_path):
    file_size = os.path.getsize(save_path)
    print(f"File size: {file_size} bytes")
else:
    print("File was not created!")

# Test with sample data similar to insurance dataset
np.random.seed(42)
ages = np.random.randint(18, 65, 100)
premiums = np.random.choice(['Low', 'Medium', 'High'], 100)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Histogram
ax1.hist(ages, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
ax1.set_title('Age Distribution', fontsize=14)
ax1.set_xlabel('Age', fontsize=12)
ax1.set_ylabel('Frequency', fontsize=12)

# Bar chart
premium_counts = pd.Series(premiums).value_counts()
ax2.bar(premium_counts.index, premium_counts.values, color=['green', 'orange', 'red'])
ax2.set_title('Premium Categories', fontsize=14)
ax2.set_xlabel('Category', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)

plt.tight_layout()
save_path2 = os.path.join(plots_dir, 'insurance_sample.png')
plt.savefig(save_path2, dpi=300, bbox_inches='tight')
plt.close()

print(f"Sample insurance plot saved to: {save_path2}")
print(f"File exists: {os.path.exists(save_path2)}")

print("\nPlot test completed!")
