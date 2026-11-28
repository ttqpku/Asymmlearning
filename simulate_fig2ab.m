% Generate simulation data for Fig. 2a, b.
% Player 1: RL agent.
% Player 2: agent using a reactive strategy (qC, qD).
% Actions: 1 = cooperation (C); 0 = defection (D).

clearvars;
clc;

%% configurable parameters 
etaC = 0.7;
etaD = 0.3;
p0 = 0.5;                 % Initial cooperation probability of the RL agent.
q0 = 0.5;                 % Initial cooperation probability of the reactive agent.
nRound = 1000;
nRepeat = 100000;          % Independent realizations for each strategy pair.
qCValues = 0:0.02:1;       % P(reactive agent cooperates | previous RL action = C).
qDValues = 0:0.02:1;       % P(reactive agent cooperates | previous RL action = D).
randomSeed = 1;

%% Validation and reproducibility
assert(all([etaC etaD p0 q0] >= 0 & [etaC etaD p0 q0] <= 1), ...
    'Learning rates and initial probabilities must be in [0, 1].');
assert(isscalar(nRound) && nRound >= 1 && nRound == fix(nRound));
assert(isscalar(nRepeat) && nRepeat >= 1 && nRepeat == fix(nRepeat));
assert(isvector(qCValues) && ~isempty(qCValues) && ...
    all(isfinite(qCValues) & qCValues >= 0 & qCValues <= 1));
assert(isvector(qDValues) && ~isempty(qDValues) && ...
    all(isfinite(qDValues) & qDValues >= 0 & qDValues <= 1));
rng(randomSeed, 'twister');
nQC = numel(qCValues);
nQD = numel(qDValues);

History_pqP1 = cell(1, nQC);
History_pqP2 = cell(1, nQC);

%% Simulation 
for cIdx = 1:nQC
    qC = qCValues(cIdx);
    meanRL = zeros(nQD, nRound);
    meanReactive = zeros(nQD, nRound);
    for dIdx = 1:nQD
        qD = qDValues(dIdx);
        p = repmat(p0, nRepeat, 1);
        actionRL = rand(nRepeat, 1) < p;
        actionReactive = rand(nRepeat, 1) < q0;
        meanRL(dIdx, 1) = mean(actionRL);
        meanReactive(dIdx, 1) = mean(actionReactive);
        for t = 2:nRound
            % RL update conditioned on the reactive agent's PREVIOUS action:
            % C: p(t) = (1 - eta_C)*p(t-1) + eta_C
            % D: p(t) = (1 - eta_D)*p(t-1)
            p(actionReactive) = (1 - etaC)*p(actionReactive) + etaC;
            p(~actionReactive) = (1 - etaD)*p(~actionReactive);
            % Both agents use previous-round information (synchronous play).
            reactiveProb = qD + (qC - qD)*double(actionRL);
            actionRL = rand(nRepeat, 1) < p;
            actionReactive = rand(nRepeat, 1) < reactiveProb;
            meanRL(dIdx, t) = mean(actionRL);
            meanReactive(dIdx, t) = mean(actionReactive);
        end
    end
    History_pqP1{cIdx} = meanRL;
    History_pqP2{cIdx} = meanReactive;
    fprintf('Completed qC = %.3f (%d/%d)\n', qC, cIdx, nQC);
end

%% Save data and full parameter metadata relative to this script
config = struct('etaC', etaC, 'etaD', etaD, 'p0', p0, 'q0', q0, ...
    'nRound', nRound, 'nRepeat', nRepeat, 'qCValues', qCValues, ...
    'qDValues', qDValues, 'randomSeed', randomSeed);
matlabVersion = version;
outputDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results');
if ~exist(outputDir, 'dir')
mkdir(outputDir); 
end
outputFile = fullfile(outputDir, sprintf( ...
    'Fig2a_etaC_%g_etaD_%g_rounds_%d_repeats_%d_seed_%d.mat', ...
    etaC, etaD, nRound, nRepeat, randomSeed));
save(outputFile, 'History_pqP1', 'History_pqP2', 'config', ...
     'matlabVersion', '-v7.3');
fprintf('Saved simulation data: %s\n', outputFile);

