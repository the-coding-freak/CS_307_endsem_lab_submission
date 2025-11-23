import numpy as np
import matplotlib.pyplot as plt

np.random.seed(None)  # Use truly random seed for different results each time
N = 8

def calculate_conflicts(positions):
    """
    positions: array of length N where positions[row] = column of rook in that row
    Returns number of column conflicts
    """
    conflicts = 0
    for c in range(N):
        count = np.sum(positions == c)
        if count > 1:
            conflicts += count - 1  # Each extra rook in same column is a conflict
    return conflicts

def calculate_energy(positions):
    """Calculate Hopfield energy using weight matrix"""
    # Convert positions to state vector (N*N vector with -1 and 1)
    state = -np.ones(N * N)
    for row, col in enumerate(positions):
        state[row * N + col] = 1
    
    # Weight matrix penalties
    A = 10.0  # Row conflict penalty
    B = 10.0  # Column conflict penalty
    
    W = np.zeros((N * N, N * N))
    for r in range(N):
        for c in range(N):
            idx = r * N + c
            # Penalize same row
            for c2 in range(N):
                if c2 != c:
                    idx2 = r * N + c2
                    W[idx, idx2] = -A
            # Penalize same column
            for r2 in range(N):
                if r2 != r:
                    idx2 = r2 * N + c
                    W[idx, idx2] = -B
    
    # Hopfield energy: E = -0.5 * s^T * W * s
    energy = -0.5 * state @ W @ state
    return energy

def is_valid_solution(positions):
    """Valid if all columns are unique (no conflicts)"""
    return len(set(positions)) == N and calculate_conflicts(positions) == 0

# Initialize: one rook per row, random columns (may have conflicts)
positions = np.array([np.random.randint(0, N) for _ in range(N)])

print(f"Initial positions (row i has rook at column positions[i]):")
print(positions)
print(f"Initial conflicts: {calculate_conflicts(positions)}")

# Track metrics
conflicts_history = []
temperature = 5.0  # Higher initial temperature
cooling_rate = 0.9995  # Slower cooling
max_iterations = 50000  # More iterations

best_positions = positions.copy()
best_conflicts = calculate_conflicts(positions)

iteration = 0
stuck_counter = 0
last_improvement = 0

while iteration < max_iterations:
    current_conflicts = calculate_conflicts(positions)
    energy_val = calculate_energy(positions)
    conflicts_history.append(energy_val)  # Now tracking energy instead
    
    # Track best solution
    if current_conflicts < best_conflicts:
        best_positions = positions.copy()
        best_conflicts = current_conflicts
        last_improvement = iteration
        print(f"Iteration {iteration}: New best! Conflicts = {best_conflicts}")
    
    # Check if valid solution found
    if is_valid_solution(positions):
        print(f"\n✓✓✓ Valid solution found at iteration {iteration}! ✓✓✓")
        break
    
    # If stuck for too long, do a random restart with some structure
    if iteration - last_improvement > 5000:
        print(f"Stuck at iteration {iteration}, performing random restart...")
        positions = np.random.permutation(N)  # Start with a permutation (valid solution)
        # Shuffle a bit to add some conflicts
        for _ in range(np.random.randint(1, 3)):
            i, j = np.random.choice(N, size=2, replace=False)
            positions[i], positions[j] = positions[j], positions[i]
        last_improvement = iteration
        stuck_counter += 1
        temperature = 5.0  # Reset temperature
        
        if stuck_counter > 5:
            print("Too many restarts, using best solution found...")
            break
    
    # Propose a swap: pick two random rows and swap their rook columns
    row1, row2 = np.random.choice(N, size=2, replace=False)
    
    # Calculate energy before swap
    old_conflicts = current_conflicts
    
    # Make swap
    positions[row1], positions[row2] = positions[row2], positions[row1]
    
    # Calculate energy after swap
    new_conflicts = calculate_conflicts(positions)
    delta_E = new_conflicts - old_conflicts
    
    # Accept or reject swap (simulated annealing)
    if delta_E < 0:
        # Always accept improvements
        pass
    elif np.random.rand() < np.exp(-delta_E / temperature):
        # Sometimes accept worse solutions
        pass
    else:
        # Reject: swap back
        positions[row1], positions[row2] = positions[row2], positions[row1]
    
    # Cool down (very slowly)
    temperature *= cooling_rate
    temperature = max(temperature, 0.001)
    
    iteration += 1

# Use best solution found
positions = best_positions

print(f"\n{'='*50}")
print(f"FINAL RESULTS")
print(f"{'='*50}")
print(f"Final positions: {positions}")
print(f"Final conflicts: {calculate_conflicts(positions)}")
print(f"Valid solution: {is_valid_solution(positions)}")
print(f"Total iterations: {iteration}")

# Create board from positions
board = np.zeros((N, N), dtype=int)
for row, col in enumerate(positions):
    board[row, col] = 1

print(f"\nFinal board:")
for row in board:
    print(' '.join(['♜' if cell == 1 else '·' for cell in row]))

# Check solution
col_counts = [np.sum(positions == c) for c in range(N)]
print(f"\nRooks per column: {col_counts}")
print(f"All columns have exactly 1 rook: {all(c == 1 for c in col_counts)}")

# ---- BOARD VISUALIZATION ----
fig, ax = plt.subplots(figsize=(9, 9))

# Create chessboard pattern
chessboard = np.zeros((N, N, 3))
for r in range(N):
    for c in range(N):
        if (r + c) % 2 == 0:
            chessboard[r, c] = [0.95, 0.95, 0.95]  # Light squares
        else:
            chessboard[r, c] = [0.35, 0.35, 0.35]  # Dark squares

ax.imshow(chessboard)

# Highlight conflicting columns in RED
for c in range(N):
    count = np.sum(positions == c)
    if count > 1:
        for r in range(N):
            rect = plt.Rectangle((c-0.5, r-0.5), 1, 1, 
                                fill=True, facecolor='red', alpha=0.25, 
                                linewidth=3, edgecolor='red')
            ax.add_patch(rect)
    elif count == 0:
        for r in range(N):
            rect = plt.Rectangle((c-0.5, r-0.5), 1, 1, 
                                fill=True, facecolor='yellow', alpha=0.2)
            ax.add_patch(rect)

# Highlight valid columns in GREEN
for c in range(N):
    if np.sum(positions == c) == 1:
        for r in range(N):
            rect = plt.Rectangle((c-0.5, r-0.5), 1, 1, 
                                fill=True, facecolor='green', alpha=0.1)
            ax.add_patch(rect)

# Place rooks
for row, col in enumerate(positions):
    # Check if this rook is in conflict
    col_count = np.sum(positions == col)
    rook_color = 'darkred' if col_count > 1 else 'darkgreen'
    
    ax.text(col, row, '♜', fontsize=45, ha='center', va='center', 
           color=rook_color, weight='bold')
    
# Grid
for i in range(N + 1):
    ax.axhline(i - 0.5, color='black', linewidth=2.5)
    ax.axvline(i - 0.5, color='black', linewidth=2.5)

ax.set_xlim(-0.5, N - 0.5)
ax.set_ylim(N - 0.5, -0.5)
ax.set_xticks(range(N))
ax.set_yticks(range(N))
ax.set_xticklabels([f'Col {i}' for i in range(N)], fontsize=10)
ax.set_yticklabels([f'Row {i}' for i in range(N)], fontsize=10)

valid_text = "✓ VALID SOLUTION ✓" if is_valid_solution(positions) else f"✗ INVALID - {calculate_conflicts(positions)} Conflicts ✗"
color = 'darkgreen' if is_valid_solution(positions) else 'darkred'
ax.set_title(f"Eight Rooks Problem - Hopfield Network\n{valid_text}", 
            fontsize=18, weight='bold', color=color, pad=20)

plt.tight_layout()
plt.savefig("rooks_board.png", dpi=150, bbox_inches='tight')
plt.close()

# ---- CONVERGENCE PLOTS ----
fig, ax = plt.subplots(figsize=(12, 6))

# Plot with log scale if needed
ax.plot(conflicts_history, linewidth=1.5, color='blue', alpha=0.8, label='Energy')
ax.axhline(y=0, color='green', linestyle='--', linewidth=3, label='Valid Solution (0 conflicts)', zorder=10)
ax.fill_between(range(len(conflicts_history)), 0, conflicts_history, alpha=0.25, color='blue')

ax.set_title("Energy vs Iteration\n(Eight Rooks Problem with Simulated Annealing)", 
             fontsize=15, weight='bold')
ax.set_xlabel("Iteration", fontsize=13)
ax.set_ylabel("Energy", fontsize=13)
ax.legend(fontsize=12, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--')

# Add statistics box
stats_text = f"Final Conflicts: {calculate_conflicts(positions)}\n"
stats_text += f"Total Iterations: {iteration}\n"
stats_text += f"Status: {'✓ SOLVED' if is_valid_solution(positions) else '✗ NOT SOLVED'}"

ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
        fontsize=11, weight='bold', 
        color='green' if is_valid_solution(positions) else 'red',
        ha='left', va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, pad=1))

plt.tight_layout()
plt.savefig("rooks_energy.png", dpi=150, bbox_inches='tight')
plt.close()

print("\n✓ Saved: rooks_board.png, rooks_energy.png")