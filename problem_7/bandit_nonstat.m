function [value] = bandit_nonstat(action)
%---------------------------------------------------------
% Non-stationary 10-armed bandit
% Each arm i has a drifting mean reward mu(i)
% Means start equal and perform independent random walks
% Reward is drawn from N(mu(action), 1)
%---------------------------------------------------------

    % persistent = keeps variables between function calls
    persistent mu

    % Initialize all 10 means to zero only once
    if isempty(mu)
        mu = zeros(1, 10);
    end

    % Sample reward from a normal distribution
    value = normrnd(mu(action), 1);

    % Update means via independent random walk
    mu = mu + normrnd(0, 0.01, [1, 10]);

end
