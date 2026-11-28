%% Distinguishing between the effects of "using two learning rates" 
%% and "learning rates corresponding to different feedback"
%% Generate results in Fig. 2e, f
clear;
clc;
close all;

% ========================================================================= 
% Set the simulation parameters
seed = 20261032;
repeats = 256;          % Independent replicates per rule-opponent combination.
rounds = 4000;          % Total interaction rounds per replicate.
burnIn = 2000;          % Initial rounds excluded from the reported averages.
errorRate = 0.01;       % Independent action implementation error for each player.
benefit = 2;
cost = 1;
chiExt = 2;             % Extortion factor for the reactive EXT strategy.
chiGen = 2;             % Generosity factor for the reactive GEN strategy.
initialProbability = 0.5;
targetC = 1;
targetD = 0;

assert(rounds > burnIn && repeats > 1);
assert(errorRate >= 0 && errorRate <= 1);
assert(isfinite(benefit) && isfinite(cost) && benefit > cost && cost > 0, ...
    'The donation game requires finite parameters with benefit > cost > 0.');
assert(isfinite(chiExt) && isfinite(chiGen) && chiExt >= 1 && chiGen >= 1, ...
    'The ZD factors must be finite and at least 1.');
rng(seed, 'twister');


scriptDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(scriptDir, 'results');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

% Define four learning rules and six common opponents
ruleNames = {'Asymmetric', 'Random assignment', 'Reversed', 'Symmetric'};

% The two columns are the rates after opponent cooperation and defection.
% Random assignment instead uses the two entries as equally likely options
% in every round, independently of the opponent's action.
rates = [0.7 0.3;
         0.7 0.3;
         0.3 0.7;
         0.5 0.5];

opponentNames = {'TFT', 'GTFT', 'WSLS', 'EXT', 'GEN'};

% Compute intended cooperation probabilities for the reactive ZD opponents.
% EXT responds to cooperation with extAfterC and to defection with zero.
extAfterC = (benefit + chiExt * cost) / (cost + chiExt * benefit);
% GEN responds to cooperation with one and to defection with genAfterD.
genAfterD = (chiGen - 1) * (benefit - cost) / (cost + chiGen * benefit);

% Columns give the next intended cooperation probability after CC, CD, DC,
% and DD, with the opponent's own action listed first.
% Every opponent starts with cooperation probability 0.5
opponentRules = [1   0    1   0;      % TFT
                 1   1/3  1   1/3;    % GTFT
                 1   0    0   1;      % WSLS
                 extAfterC 0         extAfterC 0;          % EXT
                 1         genAfterD 1         genAfterD]; % GEN

nRules = numel(ruleNames);
nOpponents = numel(opponentNames);

% Dimensions are learning rule, opponent, and replicate
focalCooperation    = zeros(nRules, nOpponents, repeats);
opponentCooperation = zeros(nRules, nOpponents, repeats);

% ========================================================================= 
% Simulate simultaneous actions and probability updates
for strategy = 1:nRules
    for opponent = 1:nOpponents
        % Initialise both players' intended cooperation probabilities.
        p = initialProbability * ones(repeats, 1);
        q = initialProbability * ones(repeats, 1);
        sumFocal    = zeros(repeats, 1);
        sumOpponent = zeros(repeats, 1);

        for t = 1:rounds
            % Sample each player's realized action with independent error.
            % Flipping an intended action with probability errorRate gives
            % actual cooperation probability errorRate + (1-2*errorRate)*p.
            a = rand(repeats, 1) < errorRate + (1 - 2 * errorRate) * p;
            b = rand(repeats, 1) < errorRate + (1 - 2 * errorRate) * q;

            % Use a fair coin for random assignment
            % Use the opponent's realized action to choose the rate under the other rules
            if strategy == 2
                chooseHigh = rand(repeats, 1) < 0.5;
                eta = rates(strategy, 1) * chooseHigh + rates(strategy, 2) * (~chooseHigh);
            else
                eta = rates(strategy, 1) * b + rates(strategy, 2) * (~b);
            end

            % Record realized cooperation
            if t > burnIn
                sumFocal = sumFocal + a;
                sumOpponent = sumOpponent + b;
            end

            % Move the learner's intended cooperation probability toward
            % targetC after opponent cooperation or targetD after defection.
            pNext = p + eta .* (targetC * b + targetD * (~b) - p);

            % Convert the realized actions to CC=1, CD=2, DC=3, DD=4 from
            % the opponent's perspective: b is its action and a is the
            % learner's action.
            stateIndex = 1 + 2 * (1 - double(b)) + (1 - double(a));
            qNext = reshape(opponentRules(opponent, stateIndex), repeats, 1);

            % Both new probabilities take effect in the next round.
            p = pNext;
            q = qNext;
        end

        % Store post-burn-in averages separately for every replicate.
        focalCooperation(strategy, opponent, :) = sumFocal / (rounds - burnIn);
        opponentCooperation(strategy, opponent, :) = sumOpponent / (rounds - burnIn);
        fprintf('%s vs %s completed\n', ruleNames{strategy}, opponentNames{opponent});
    end
end

% ========================================================================= 
% Summarise the fixed opponent set
pairCooperation = (focalCooperation + opponentCooperation) / 2;
focalPayoff = benefit * opponentCooperation - cost * focalCooperation;

% average across independent replicates within each opponent.
pairByOpponent = mean(pairCooperation, 3);
payoffByOpponent = mean(focalPayoff, 3);
sePairByOpponent = std(pairCooperation, 0, 3) / sqrt(repeats);
sePayoffByOpponent = std(focalPayoff, 0, 3) / sqrt(repeats);

% average cooperation rate and payoff across all opponents
pairAverage = mean(pairByOpponent, 2);
payoffAverage = mean(payoffByOpponent, 2);

% Propagate independent Monte Carlo variances through the equal-weight mean.
sePairAverage = sqrt(sum(sePairByOpponent.^2, 2)) / nOpponents;
sePayoffAverage = sqrt(sum(sePayoffByOpponent.^2, 2)) / nOpponents;
ciPair = 1.96 * sePairAverage;
ciPayoff = 1.96 * sePayoffAverage;

summary = table(ruleNames', pairAverage, ciPair, payoffAverage, ciPayoff, ...
    'VariableNames', ...
    {'Rule', 'PairCooperation', 'PairCooperationCI95HalfWidth', 'FocalPayoff', ...
    'FocalPayoffCI95HalfWidth'});
writetable(summary, fullfile(outputDir,...
    'compare_learning_rate_assignment_averageAcrossAll.xlsx'));


% ========================================================================= 
% Save the cooperation and payoff estimates for each rule-opponent pair
details = table();
for strategy = 1:nRules
    for opponent = 1:nOpponents
        row = table(ruleNames(strategy), opponentNames(opponent), ...
            pairByOpponent(strategy, opponent), 1.96 * sePairByOpponent(strategy, opponent), ...
            payoffByOpponent(strategy, opponent), 1.96 * sePayoffByOpponent(strategy, opponent), ...
            'VariableNames', {'Rule', 'Opponent', 'PairCooperation', ...
            'PairCooperationCI95HalfWidth', 'FocalPayoff', 'FocalPayoffCI95HalfWidth'});
        details = [details; row]; 
    end
end
writetable(details, fullfile(outputDir,...
    'compare_learning_rate_assignment_averageby_opponent.xlsx'));



%% Read the two Excel files and plot

T_all = readtable('results/compare_learning_rate_assignment_averageAcrossAll.xlsx', ...
    'Sheet', 'Sheet1', 'TextType', 'string');

T_opp = readtable('results/compare_learning_rate_assignment_averageby_opponent.xlsx', ...
    'Sheet', 'Sheet1', 'TextType', 'string');

ruleNames = ["Asymmetric", "Random assignment", "Reversed", "Symmetric"];
opponentNames = ["TFT", "GTFT", "WSLS", "EXT", "GEN"];

colors = [185  75  73;   % Asymmetric
          196 150  75;   % Random assignment
           79 118 162;   % Reversed
          133 137 144] / 255;  % Symmetric


nRules = numel(ruleNames);
nOpponents = numel(opponentNames);
xRules = (1:nRules)';

% Match the summary rows to the order of ruleNames and colors.
[found, rowOrder] = ismember(ruleNames, T_all.Rule);
assert(all(found), 'The summary table is missing a learning rule.');
T_all = T_all(rowOrder, :);

% ========================================================================= 
% Mean pair cooperation across all opponents
figure(1);
bars = bar(xRules, T_all.PairCooperation, 0.4, 'FaceColor', 'flat');
bars.CData = colors;
hold on;

xlim([0.5,4.5]);
xticks(xRules);
ylim([0 1]);
set(gca, 'ytick', 0:0.5:1);
set(gcf, 'Position', [200 200 130 100]); 
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 
box off;

% ========================================================================= 
% Mean pair cooperation against each opponent
% Rows are opponents and columns are learning rules.
pairByOpponent = zeros(nOpponents, nRules);
ciByOpponent = zeros(nOpponents, nRules);
for i = 1:nRules
    for j = 1:nOpponents
        idx = (T_opp.Rule == ruleNames(i)) & ...
              (T_opp.Opponent == opponentNames(j));

        assert(nnz(idx) == 1, 'Expected one row per rule-opponent pair.');

        pairByOpponent(j, i) = T_opp.PairCooperation(idx);
        ciByOpponent(j, i) = T_opp.PairCooperationCI95HalfWidth(idx);
    end
end
figure(2);
bars = bar(pairByOpponent, 'grouped');
hold on;
for i = 1:nRules
    bars(i).FaceColor = colors(i, :);
end
xticks(1:nOpponents);
ylim([0 1]);
set(gca, 'ytick', 0:0.5:1);
set(gcf, 'Position', [200 200 400 100]); 
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6;
box off;

% ========================================================================= 
% Mean learner payoff across opponents
figure(3);
bars = bar(xRules, T_all.FocalPayoff, 0.4, 'FaceColor', 'flat');
bars.CData = colors;
hold on;
xlim([0.5,4.5]);
ylim([0.18,0.82]);
xticks(xRules);
set(gcf, 'Position', [200 200 130 100]); 
ax = gca;
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6;
box off;
