function modifiedEpsilonGreedy()
%----------------------------------------------------------
% Modified epsilon-greedy for NON-STATIONARY 10-armed bandit
% Uses constant step-size alpha instead of sample averages
% Runs for 10,000 steps as recommended
%----------------------------------------------------------

    epsilon = 0.1;      % exploration rate
    alpha   = 0.1;      % constant step-size
    steps   = 10000;    

    Q = zeros(1,10);    % action-value estimates
    actionCounts = zeros(1,10);
    rewards = zeros(1, steps);

    for t = 1:steps

        % exploration vs exploitation
        if rand < epsilon
            a = randi([1 10]);    % explore
        else
            [~, a] = max(Q);      % exploit
        end

        % reward from non-stationary bandit
        r = bandit_nonstat(a);
        rewards(t) = r;
        actionCounts(a) = actionCounts(a) + 1;

        % constant step-size update
        Q(a) = Q(a) + alpha * (r - Q(a));
    end

    % Results
    fprintf("\n=== Modified Epsilon-Greedy Results (Non-Stationary Bandit) ===\n");
    disp("Final Q-values:");
    disp(Q);

    disp("Action selection counts:");
    disp(actionCounts);

    fprintf("Most selected action: %d\n", find(actionCounts == max(actionCounts)));

    % plot average reward curve
    figure;
    plot(movmean(rewards, 200));
    title('Modified Epsilon-Greedy Average Reward (Moving Mean, window = 200)');
    xlabel('Time step');
    ylabel('Average reward');
end
