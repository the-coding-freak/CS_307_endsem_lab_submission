import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)
N = 10

# Generate random city coordinates
coords = np.random.rand(N, 2)
dist = np.sqrt(((coords[:, None, :] - coords[None, :, :])**2).sum(axis=2))

def tour_to_matrix(tour):
    """Convert tour array to NxN matrix"""
    V = np.zeros((N, N), dtype=int)
    for i, city in enumerate(tour):
        V[city, i] = 1
    return V

def matrix_to_tour(V):
    """Convert NxN matrix to tour array"""
    return np.argmax(V, axis=1)

def calculate_tour_distance(tour):
    """Calculate total distance of a tour"""
    return sum(dist[tour[i], tour[(i+1)%N]] for i in range(N))

def energy_from_tour(tour):
    """Calculate energy directly from tour (just the distance)"""
    return calculate_tour_distance(tour)

# Initialize with a random valid tour
tour = np.arange(N)
np.random.shuffle(tour)

print(f"Initial tour: {tour}")
print(f"Initial distance: {calculate_tour_distance(tour):.4f}")

energies = []
best_tour = tour.copy()
best_distance = calculate_tour_distance(tour)

T = 0.1  # Temperature for simulated annealing
cooling_rate = 0.995

# Simulated annealing with 2-opt swaps
for iteration in range(5000):
    current_distance = calculate_tour_distance(tour)
    energies.append(current_distance)
    
    # 2-opt swap: reverse a segment of the tour
    i = np.random.randint(0, N-1)
    j = np.random.randint(i+1, N)
    
    # Propose new tour by reversing segment [i:j+1]
    new_tour = tour.copy()
    new_tour[i:j+1] = new_tour[i:j+1][::-1]
    
    new_distance = calculate_tour_distance(new_tour)
    delta_E = new_distance - current_distance
    
    # Accept or reject based on Metropolis criterion
    if delta_E < 0 or np.random.rand() < np.exp(-delta_E / T):
        tour = new_tour
        if new_distance < best_distance:
            best_tour = tour.copy()
            best_distance = new_distance
    
    # Cool down
    if iteration % 10 == 0:
        T *= cooling_rate

print(f"\nBest tour found: {best_tour}")
print(f"Best distance: {best_distance:.4f}")

# ---- ROUTE PLOT ----
plt.figure(figsize=(8, 6))
for i in range(N):
    x1, y1 = coords[best_tour[i]]
    x2, y2 = coords[best_tour[(i+1)%N]]
    plt.plot([x1, x2], [y1, y2], 'b-', alpha=0.6, linewidth=2)
    # Add arrows to show direction
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    plt.arrow(mid_x - dx*0.1, mid_y - dy*0.1, dx*0.2, dy*0.2,
              head_width=0.025, head_length=0.02, fc='blue', ec='blue', alpha=0.7)

plt.scatter(coords[:,0], coords[:,1], s=200, c='red', zorder=5, 
            edgecolors='black', linewidth=2)

for i in range(N):
    plt.text(coords[i,0], coords[i,1], str(i), 
             ha='center', va='center', fontsize=12, fontweight='bold', color='white')

# Mark start city
plt.scatter(coords[best_tour[0],0], coords[best_tour[0],1], 
            s=300, c='green', zorder=4, marker='*', edgecolors='black', linewidth=2)

plt.title(f"TSP Route (Simulated Annealing)\nTotal Distance: {best_distance:.4f}", fontsize=14)
plt.xlabel("X coordinate")
plt.ylabel("Y coordinate")
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.tight_layout()
plt.savefig("tsp_route.png", dpi=150)
plt.close()

# ---- ENERGY PLOT ----
plt.figure(figsize=(10, 5))
plt.plot(energies, linewidth=1, alpha=0.7)
plt.plot(np.minimum.accumulate(energies), 'r-', linewidth=2, label='Best so far')
plt.title("Distance vs Iteration (TSP with Simulated Annealing)", fontsize=14)
plt.xlabel("Iteration", fontsize=12)
plt.ylabel("Total Distance", fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("tsp_energy.png", dpi=150)
plt.close()

print("\nSaved: tsp_route.png, tsp_energy.png")

# Show final tour order
print(f"\nTour order: {' -> '.join(map(str, best_tour))} -> {best_tour[0]}")