import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import poisson
from mpl_toolkits.mplot3d import Axes3D
import time

# --- Constants ---
MAX_BIKES = 20
MAX_MOVE = 5
RENTAL_REWARD = 10
MOVE_COST = 2
DISCOUNT = 0.9
PARKING_COST = 4
PARKING_LIMIT = 10

# Poisson expectations
EXPECTED_REQUEST_1 = 3
EXPECTED_REQUEST_2 = 4
EXPECTED_RETURN_1 = 3
EXPECTED_RETURN_2 = 2

POISSON_UPPER_BOUND = 11

def solve_gbike_modified():
    P_req1 = poisson.pmf(np.arange(POISSON_UPPER_BOUND), EXPECTED_REQUEST_1)
    P_req2 = poisson.pmf(np.arange(POISSON_UPPER_BOUND), EXPECTED_REQUEST_2)
    P_ret1 = poisson.pmf(np.arange(POISSON_UPPER_BOUND), EXPECTED_RETURN_1)
    P_ret2 = poisson.pmf(np.arange(POISSON_UPPER_BOUND), EXPECTED_RETURN_2)

    print("Precomputing transitions and rewards...")
    R_morning = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1))
    T_morning = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1, MAX_BIKES + 1, MAX_BIKES + 1))
    
    for n1 in range(MAX_BIKES + 1):
        for n2 in range(MAX_BIKES + 1):
            for req1, p_req1 in enumerate(P_req1):
                for req2, p_req2 in enumerate(P_req2):
                    prob_req = p_req1 * p_req2
                    
                    valid_rentals_1 = min(n1, req1)
                    valid_rentals_2 = min(n2, req2)
                    
                    reward = (valid_rentals_1 + valid_rentals_2) * RENTAL_REWARD
                    R_morning[n1, n2] += prob_req * reward
                    
                    left_1 = n1 - valid_rentals_1
                    left_2 = n2 - valid_rentals_2
                    
                    for ret1, p_ret1 in enumerate(P_ret1):
                        for ret2, p_ret2 in enumerate(P_ret2):
                            prob_total = prob_req * p_ret1 * p_ret2
                            
                            next_n1 = min(left_1 + ret1, MAX_BIKES)
                            next_n2 = min(left_2 + ret2, MAX_BIKES)
                            
                            T_morning[n1, n2, next_n1, next_n2] += prob_total
                            
    print("Precomputation complete.")

    V = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1))
    policy = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1), dtype=int)
    
    iteration = 0
    while True:
        # --- Policy Evaluation ---
        while True:
            delta = 0
            new_V = np.copy(V)
            
            for i in range(MAX_BIKES + 1):
                for j in range(MAX_BIKES + 1):
                    action = policy[i, j]
                    
                    m1 = max(min(i - action, MAX_BIKES), 0)
                    m2 = max(min(j + action, MAX_BIKES), 0)
                    
                    # --- Modified Cost Logic ---
                    
                    if action > 0:
                        cost_move = (action - 1) * MOVE_COST
                    else:
                        cost_move = abs(action) * MOVE_COST
                    
                    cost_parking = 0
                    if m1 > PARKING_LIMIT:
                        cost_parking += PARKING_COST
                    if m2 > PARKING_LIMIT:
                        cost_parking += PARKING_COST
                    
                    r_total_cost = -(cost_move + cost_parking)
                    
                    r_rent = R_morning[m1, m2]
                    v_next = np.sum(T_morning[m1, m2] * V)
                    
                    val = r_total_cost + r_rent + DISCOUNT * v_next
                    new_V[i, j] = val
                    delta = max(delta, abs(val - V[i, j]))
            
            V = new_V
            if delta < 1e-4:
                break
        
        # --- Policy Improvement ---
        print(f"Iteration {iteration}: Policy Improvement...")
        policy_stable = True
        
        for i in range(MAX_BIKES + 1):
            for j in range(MAX_BIKES + 1):
                old_action = policy[i, j]
                
                best_action = old_action
                best_val = -float('inf')
                
                min_move = -min(j, MAX_MOVE)
                max_move = min(i, MAX_MOVE)
                
                for action in range(min_move, max_move + 1):
                    m1 = max(min(i - action, MAX_BIKES), 0)
                    m2 = max(min(j + action, MAX_BIKES), 0)
                    
                    # --- Modified Cost Logic (Same as above) ---
                    if action > 0:
                        cost_move = (action - 1) * MOVE_COST
                    else:
                        cost_move = abs(action) * MOVE_COST
                    
                    cost_parking = 0
                    if m1 > PARKING_LIMIT:
                        cost_parking += PARKING_COST
                    if m2 > PARKING_LIMIT:
                        cost_parking += PARKING_COST
                    
                    r_total_cost = -(cost_move + cost_parking)
                    
                    r_rent = R_morning[m1, m2]
                    v_next = np.sum(T_morning[m1, m2] * V)
                    
                    val = r_total_cost + r_rent + DISCOUNT * v_next
                    
                    if val > best_val + 1e-6:
                        best_val = val
                        best_action = action
                
                policy[i, j] = best_action
                if old_action != best_action:
                    policy_stable = False
        
        if policy_stable:
            print(f"Policy stable at iteration {iteration}")
            break
        iteration += 1

    return V, policy

def plot_results(V, policy):
    # Heatmap of Policy
    plt.figure(figsize=(10, 8))
    sns.heatmap(policy, annot=True, fmt="d", cmap="coolwarm", cbar_kws={'label': 'Net Bikes Moved (1->2)'})
    plt.title("Modified Optimal Policy (Free Shuttle + Parking Cost)")
    plt.xlabel("Bikes at Location 2")
    plt.ylabel("Bikes at Location 1")
    plt.gca().invert_yaxis()
    plt.savefig("policy_heatmap_modified.png")
    
    # 3D Plot of Value Function
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    x = np.arange(MAX_BIKES + 1)
    y = np.arange(MAX_BIKES + 1)
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, V, cmap='viridis')
    ax.set_xlabel('Bikes at Location 2')
    ax.set_ylabel('Bikes at Location 1')
    ax.set_zlabel('Value Function')
    ax.set_title('Modified Optimal Value Function')
    plt.savefig("value_function_3d_modified.png")

if __name__ == "__main__":
    start_time = time.time()
    print("Starting Modified Gbike Solver...")
    V, policy = solve_gbike_modified()
    print(f"Solved in {time.time() - start_time:.2f} seconds")
    plot_results(V, policy)
    print("Results saved to policy_heatmap_modified.png and value_function_3d_modified.png")
