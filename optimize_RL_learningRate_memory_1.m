% OPTIMIZE_RL_LEARNING_RATES_MEMORY_ONE
% Optimize eta_C and eta_D against randomly sampled memory-one opponents,
% then plot learning-rate and cooperation trajectories directly in memory.
% eta_C: learning rate after opponent cooperation; eta_D: after defection.
% Actions: 1 = cooperation; 0 = defection. All updates use realized actions.
% Each repetition samples a new opponent set, held fixed during optimization.
% Generate and plot the results in Fig. 3a, b

%% Optimize reactive learning parameters (eta_C, eta_D)
% Well-mixed population: N = 50; independent action execution errors
clearvars;
clc;
rng(1, 'twister'); % Fixed seed for this serial implementation.

% ------------------ basic settings ------------------
N           = 50;
numOpp      = N - 1;        % opponents
T           = 500;          % rounds per repeated game
runsPerEval = 1000;         % independent runs to average
nRepeat = 100;
eta_min   = 1e-3;    % restricted range: [eta_min, eta_max]
eta_max   = 1.0;

%  Execution error: First select the intended action, then 
% independently reverse the action (C <-> D) 
% with a specified probability.
% A value of 0 indicates no execution error; 
% errors for both sides can be set separately
execError_RL  = 0.05;
execError_opp = 0.05;


% ------------------ hyperparameters ------------------
maxIter   = 500;      % Maximum number of optimization iterations.
eps_grad  = 1e-3;     % Forward finite-difference step.
alpha0    = 0.05;      % Initial line-search step size.
beta      = 0.8;      % Backtracking contraction factor.
tol_grad  = 1e-3;     % Stopping threshold for the estimated gradient norm.
tol_f     = 1e-5;     % Stopping threshold for objective-value changes.
maxLS     = 20;       % Maximum line-search attempts per iteration.


eta_C_cell = cell(1,nRepeat);
eta_D_cell = cell(1,nRepeat);
f0_cell = cell(1,nRepeat);
best_iter_list = zeros(1,nRepeat);


for re = 1:nRepeat

opponents_p1 = rand(numOpp, 1);
opponents_p2 = rand(numOpp, 1);
opponents_p3 = rand(numOpp, 1);
opponents_p4 = rand(numOpp, 1);
%%  Initial Learning Rate Parameter of RL
eta_C = 0.5;
eta_D = 0.5;


% Record the best value
best_etaC = eta_C;
best_etaD = eta_D;
best_f    = -inf;
best_iter = 0;

prev_f = -inf;

eta_C_list = zeros(1,maxIter);
eta_D_list = zeros(1,maxIter);
f0_list = zeros(1,maxIter);


for iter = 1:maxIter
    
    % Evaluate the population cooperation objective at the current rates.
    f0 = evaluate_group_coop(eta_C, eta_D, ...
        opponents_p1, opponents_p2, opponents_p3, opponents_p4, ...
        T, runsPerEval, execError_RL, execError_opp);
    
    % Record the best evaluated iterate.
    if f0 > best_f
        best_f    = f0;
        best_etaC = eta_C;
        best_etaD = eta_D;
        best_iter = iter;
    end
    
    % Estimate the eta_C derivative by a forward difference.
    fC = evaluate_group_coop(eta_C + eps_grad, eta_D, ...
        opponents_p1, opponents_p2, opponents_p3, opponents_p4, ...
        T, runsPerEval, execError_RL, execError_opp);
    gradC = (fC - f0) / eps_grad;
    
    % Estimate the eta_D derivative by a forward difference.
    fD = evaluate_group_coop(eta_C, eta_D + eps_grad,...
        opponents_p1, opponents_p2, opponents_p3, opponents_p4,...
        T, runsPerEval, execError_RL, execError_opp);
    gradD = (fD - f0) / eps_grad;
    
    g = [gradC, gradD];
    gnorm = norm(g);
    
    fprintf('%d\t%.3f\t%.3f\t%.4f\t|g|=%.4f\n', iter, eta_C, eta_D, f0, gnorm);
    eta_C_list(iter) = eta_C;
    eta_D_list(iter) = eta_D;
    f0_list(iter) = f0;
    
    % Stop when the estimated gradient norm is small.
    if gnorm < tol_grad
        fprintf('Gradient norm below threshold. Stop.\n');
        break;
    end
    
    % Stop when the objective-value change is small.
    if iter > 1 && abs(f0 - prev_f) < tol_f
        fprintf('Function improvement below threshold. Stop.\n');
        break;
    end
    
    % Retain the current rates for the line search.
    eta_C_old = eta_C;
    eta_D_old = eta_D;
    
    % Normalize the estimated ascent direction.
    direction = g / gnorm;   % Estimated gradient-ascent direction.
    
    % Backtracking search: accept any strict estimated improvement.
    alpha = alpha0;
    improved = false;
    
    for ls = 1:maxLS
        eta_C_new = eta_C_old + alpha * direction(1);
        eta_D_new = eta_D_old + alpha * direction(2);
        
        % Project the proposed rates onto the feasible interval.
        eta_C_new = min(max(eta_C_new, eta_min), eta_max);
        eta_D_new = min(max(eta_D_new, eta_min), eta_max);
        
        % Evaluate the proposed rates.
        f_new = evaluate_group_coop(eta_C_new, eta_D_new, ...
        opponents_p1, opponents_p2, opponents_p3, opponents_p4,...
        T, runsPerEval, execError_RL, execError_opp);
    
        
        % Accept a strict estimated improvement.
        if f_new > f0
            eta_C = eta_C_new;
            eta_D = eta_D_new;
            improved = true;
            break;
        else
            alpha = alpha * beta;  % Reduce the step size and try again.
        end
    end
    
    if ~improved
        % Stop if no tested step improves the estimated objective.
        fprintf('Line search failed to improve. Stop.\n');
        break;
    end
    
    prev_f = f0;
end

fprintf('\nBest found: eta_C = %.4f, eta_D = %.4f, group coop = %.4f\n', ...
    best_etaC, best_etaD, best_f);
eta_C_cell{re} = eta_C_list;
eta_D_cell{re} = eta_D_list;
f0_cell{re} = f0_list;
best_iter_list(re) = best_iter;
disp(['re: ', num2str(re)]);
end


%% Plot optimization trajectories
idx = [];
for i = 1:length(best_iter_list)
    if  best_iter_list(i) > 5
        if f0_cell{i}(best_iter_list(i))-f0_cell{i}(1) > 0.02
            idx = [idx,i];
        end
    end
end
if isempty(idx)
    warning('No runs satisfy the original plotting criteria; no curves plotted.');
end
plotIterations = 80;
eta_C_trajectory = zeros(length(best_iter_list),plotIterations);
eta_D_trajectory = zeros(length(best_iter_list),plotIterations);
f0_trajectory = zeros(length(best_iter_list),plotIterations);
figure(1)
clf
for cnt = 1:length(idx)
    i = idx(cnt);
    lastIter = min(best_iter_list(i),plotIterations);
    eta_C_trajectory(i,1:lastIter) = eta_C_cell{i}(1:lastIter);
    eta_C_trajectory(i,lastIter + 1:plotIterations) = eta_C_trajectory(i,lastIter);
    plot(1:plotIterations,eta_C_trajectory(i,:),'Color',[0.73, 0.81, 0.90],'LineWidth',0.3);
    hold on
end
if ~isempty(idx)
plot(1:plotIterations,mean(eta_C_trajectory(idx,:),1),'Color',[11, 89, 167]/255,'LineWidth',1.2);
end
set(gca, 'Box', 'on', ...                                         % box
         'XGrid', 'off', 'YGrid', 'off', ...                      % Grid: off
         'TickDir', 'in', 'TickLength', [.015 .015], ...          % Ticks
         'XMinorTick', 'off', 'YMinorTick', 'off', ...            % MinorTicks: off
         'FontName', 'arial', ...                                 % font
         'FontSize', 10)                                          % fontsize
set(gcf, 'Position', [200 200 180 130]); 
xlim([0.5,80.5]);
ylim([-0.02,1.02]);
set(gca,'ytick',0:0.5:1);
set(gca,'xtick',[5,40,75]);
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 
box on


figure(2)
clf
for cnt = 1:length(idx)
    i = idx(cnt);
    lastIter = min(best_iter_list(i),plotIterations);
    eta_D_trajectory(i,1:lastIter) = eta_D_cell{i}(1:lastIter);
    eta_D_trajectory(i,lastIter + 1:plotIterations) = eta_D_trajectory(i,lastIter);
    plot(1:plotIterations,eta_D_trajectory(i,:),'Color',[0.9375, 0.808, 0.551],'LineWidth',0.3);
    hold on
end
if ~isempty(idx)
plot(1:plotIterations,mean(eta_D_trajectory(idx,:),1),'Color',[223, 157, 26]/255,'LineWidth',1.2);
end
set(gca, 'Box', 'on', ...                                         % box
         'XGrid', 'off', 'YGrid', 'off', ...                      % Grid: off
         'TickDir', 'in', 'TickLength', [.015 .015], ...          % Ticks
         'XMinorTick', 'off', 'YMinorTick', 'off', ...            % MinorTicks: off
         'FontName', 'arial', ...                                 % font
         'FontSize', 10)                                          % fontsize
set(gcf, 'Position', [200 200 180 130]); 
xlim([0.5,80.5]);
ylim([-0.02,1.02]);
set(gca,'ytick',0:0.5:1);
set(gca,'xtick',[5,40,75]);
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 
box on



figure(3)
clf
for cnt = 1:length(idx)
    i = idx(cnt);
    lastIter = min(best_iter_list(i),plotIterations);
    f0_trajectory(i,1:lastIter) = f0_cell{i}(1:lastIter);
    f0_trajectory(i,lastIter + 1:plotIterations) = f0_trajectory(i,lastIter);
    plot(1:plotIterations, f0_trajectory(i,:),'Color',[0.8,0.8,0.8],'LineWidth',0.3);
    hold on
end
if ~isempty(idx)
plot(1:plotIterations,mean(f0_trajectory(idx,:),1),'Color',[0.2,0.2,0.2],'LineWidth',1.2);
end
set(gca, 'Box', 'on', ...                                         % box
         'XGrid', 'off', 'YGrid', 'off', ...                      % Grid: off
         'TickDir', 'in', 'TickLength', [.015 .015], ...          % Ticks
         'XMinorTick', 'off', 'YMinorTick', 'off', ...            % MinorTicks: off
         'FontName', 'arial', ...                                 % font
         'FontSize', 10)                                          % fontsize
set(gcf, 'Position', [200 200 180 130]); 
xlim([0.5,80.5]);
ylim([0.4,0.7]);
set(gca,'ytick',0.4:0.1:0.7);
set(gca,'xtick',[5,40,75]);
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 
box on

%% -------- function: evaluate the cooperation level in the system --------
function group_coop = evaluate_group_coop(eta_C, eta_D, p1_list, p2_list, p3_list, p4_list, T, runsPerEval, execError_RL, execError_opp)
    % Evaluate the original population-weighted cooperation objective.
    numOpp = numel(p1_list);
    
    % Mean realized cooperation against each memory-one opponent.
    rl_coop_all   = zeros(numOpp, 1);
    opp_coop_all  = zeros(numOpp, 1);
    
    for j = 1:numOpp
        p1 = p1_list(j);
        p2 = p2_list(j);
        p3 = p3_list(j);
        p4 = p4_list(j);
        
        coop_rl_runs  = zeros(runsPerEval,1);
        coop_opp_runs = zeros(runsPerEval,1);
        
        % Average independent simulations for each opponent.
        for r = 1:runsPerEval
            [coop_rl, coop_opp] = simulate_RL_vs_memory_one(eta_C, eta_D, p1, p2, p3, p4, T, execError_RL, execError_opp);
            coop_rl_runs(r)  = coop_rl;
            coop_opp_runs(r) = coop_opp;
        end
        
        rl_coop_all(j)  = mean(coop_rl_runs);
        opp_coop_all(j) = mean(coop_opp_runs);
    end
    
    % Average the RL agent cooperation over all opponents.
    rl_coop_overall = mean(rl_coop_all);
    
    % Weight the RL agent as one individual and each opponent as one individual.
    N = numOpp + 1;
    group_coop = (rl_coop_overall + sum(opp_coop_all)) / N;
end


%% -------- function: simulate RL vs one memory-one strategy --------
function [coop_RL, coop_opp] = simulate_RL_vs_memory_one(eta_C, eta_D,...
    p1, p2, p3, p4, T, execError_RL, execError_opp)
    % Simulate an RL agent against a memory-one opponent.
    % Return both agents' realized cooperation averaged over all T rounds.

    % Initial intended cooperation probabilities.
    sigma   = 0.5;   % RL intended cooperation probability.
    p0_opp  = 0.5;   % Opponent initial cooperation probability.

    % First round.
    a_RL   = rand < sigma;    % RL intended first action.
    a_opp  = rand < p0_opp;   % Opponent intended first action.

    % Apply independent execution errors to both intended actions.
    a_RL  = apply_execution_error(a_RL, execError_RL);
    a_opp = apply_execution_error(a_opp, execError_opp);

    coopCount_RL  = double(a_RL);
    coopCount_opp = double(a_opp);

    % Store realized actions for the next-round updates.
    a_RL_prev  = a_RL;
    a_opp_prev = a_opp;

    % Remaining rounds.
    for t = 2:T

        % Update the RL probability from the opponent's previous realized action.
        if a_opp_prev == 1
            % Previous opponent action: cooperation.
            sigma = sigma + eta_C * (1 - sigma);
        else
            % Previous opponent action: defection.
            sigma = sigma - eta_D * sigma;
        end
        sigma = min(max(sigma, 0), 1);  % Clamp the probability to [0, 1].

        % Sample the RL intended action.
        a_RL = rand < sigma;

        
        % p1, p2, p3, p4 correspond to CC, CD, DC, DD (opponent first).
        if a_opp_prev == 1 && a_RL_prev == 1
            a_opp = rand < p1;
        elseif a_opp_prev == 1 && a_RL_prev == 0
            a_opp = rand < p2;
        elseif a_opp_prev == 0 && a_RL_prev == 1
            a_opp = rand < p3;
        else
            a_opp = rand < p4;
        end

        % Apply independent execution errors.
        a_RL  = apply_execution_error(a_RL, execError_RL);
        a_opp = apply_execution_error(a_opp, execError_opp);

        % Count realized cooperative actions.
        coopCount_RL  = coopCount_RL  + a_RL;
        coopCount_opp = coopCount_opp + a_opp;

        % Store realized actions for the next round.
        a_RL_prev  = a_RL;
        a_opp_prev = a_opp;
    end

    coop_RL  = coopCount_RL  / T;
    coop_opp = coopCount_opp / T;
end


%% -------- function: execution error --------
function actual_action = apply_execution_error(intended_action, error_prob)
    % Do not consume an additional random draw when error_prob is zero.
    actual_action = intended_action;
    if error_prob > 0
        actual_action = xor(intended_action, rand < error_prob);
    end
end
