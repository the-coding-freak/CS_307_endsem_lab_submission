function epsilonGreedyBinaryBandit()
    %------------------------------------------------------------
    % Runs epsilon-greedy algorithm on:
    %   1. binaryBanditA.m
    %   2. binaryBanditB.m
    %
    % Prints estimated values, action selection counts,
    % and which action was learned as optimal.
    %
    %------------------------------------------------------------

    epsilon = 0.1;          % exploration rate
    steps = 2000;           % number of iterations
    bandits = {@binaryBanditA, @binaryBanditB};
    banditNames = {'Bandit A', 'Bandit B'};

    for i = 1:2
        fprintf("Running epsilon-greedy on %s\n", banditNames{i});

        [Q, N] = runEpsilonGreedy(bandits{i}, epsilon, steps);

        fprintf("Final Q-values after %d steps:\n", steps);
        fprintf("Q(1) = %.4f, Q(2) = %.4f\n", Q(1), Q(2));

        fprintf("Action selection counts:\n");
        fprintf("N(1) = %d,  N(2) = %d\n", N(1), N(2));

        if Q(2) > Q(1)
            fprintf("Learned optimal action: 2\n");
        else
            fprintf("Learned optimal action: 1\n");
        end

    end
end


% Helper function: epsilon-greedy algorithm
function [Q, N] = runEpsilonGreedy(env, epsilon, steps)
    Q = [0 0];  % estimated values of actions
    N = [0 0];  % counts of actions

    for t = 1:steps

        % exploration vs exploitation
        if rand < epsilon
            a = randi([1 2]);  % random action
        else
            [~, a] = max(Q);   % greedy action
        end

        % get reward from bandit
        r = env(a);

        % update counts
        N(a) = N(a) + 1;

        % sample-average update
        Q(a) = Q(a) + (r - Q(a)) / N(a);
    end
end
