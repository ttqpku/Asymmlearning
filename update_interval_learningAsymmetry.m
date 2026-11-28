
% Compare learning-rate asymmetry across different update intervals.
% Each column of replicateAsymmetry contains the replicate averages for
% each update interval
% Generate the results for Fig. 4c

totalRounds = 1200000;
HValues = [20; 40; 60; 80; 100]; % Update interval
N = 100;
R = 100; % number of repetition
b = 2;
beta = 1;
mutationRate = 0.05;



rng(20261029, 'twister'); % seed 
updates = totalRounds ./ HValues;
asymmetryHistory = cell(numel(HValues), 1);
replicateIndex = (1:R)';
mask = reshape(~eye(N), 1, N, N); % to exclude self-interaction

for hIndex = 1:numel(HValues)
    H = HValues(hIndex);
    numUpdates = updates(hIndex);

    % Start every population with symmetric learning rates.
    etaC = 0.5 * ones(R, N);
    etaD = etaC;
    p = 0.5 * ones(R, N, N); %
    % p(r,i,j): the cooperation propensity of i to j in the rth repetition
    
    asymmetryTrajectory = zeros(R, numUpdates + 1);
    asymmetryTrajectory(:, 1) = mean(etaC - etaD, 2);

    for update = 1:numUpdates
        score = zeros(R, N); % set to 0 before each update
        etaCByAgent = reshape(etaC, R, N, 1);
        etaDByAgent = reshape(etaD, R, N, 1);

        % Play H rounds of the donation game with the current learning
        % rates (etaC, etaD)
        for round = 1:H
            action = (rand(R, N, N) < p) & mask;
            opponentAction = permute(action, [1 3 2]);
            score = score + sum(b .* opponentAction - action, 3);

            % Learn toward .9 after cooperation and .1 after defection.
            learningRate = etaCByAgent .* opponentAction ...
                + etaDByAgent .* (~opponentAction);
            target = 0.1 + 0.8 .* opponentAction;
            % if opppnent cooperates, target: 0.9;
            % if opppnent defects, target: 0.1;
            p = p + learningRate .* (target - p);
        end
        score = score / (H * (N - 1));



        % Choose one focal agent and a different role model per replicate.
        focal = randi(N, R, 1);
        offset = randi(N - 1, R, 1);
        roleModel = mod(focal - 1 + offset, N) + 1;
        focalIndex = sub2ind([R N], replicateIndex, focal);
        modelIndex = sub2ind([R N], replicateIndex, roleModel);

        % Mutate to a random pair of learning rates, or attempt imitation.
        mutate = rand(R, 1) < mutationRate;
        payoffDifference = score(modelIndex) - score(focalIndex);
        imitate = ~mutate & (rand(R, 1) < 1 ./ (1 + exp(-beta * payoffDifference)));

        etaC(focalIndex(imitate)) = etaC(modelIndex(imitate));
        etaD(focalIndex(imitate)) = etaD(modelIndex(imitate));
        etaC(focalIndex(mutate)) = 0.01 + 0.98 * rand(nnz(mutate), 1); % mutation in [0.01,0.99]
        etaD(focalIndex(mutate)) = 0.01 + 0.98 * rand(nnz(mutate), 1);
        % Record population mean asymmetry after the evolutionary update.
        asymmetryTrajectory(:, update + 1) = mean(etaC - etaD, 2);
    end

    asymmetryHistory{hIndex} = asymmetryTrajectory;
    disp(['hIndex: ', num2str(hIndex)]);
end


paramTag = sprintf('N%d_R%d_b%g_beta%g_mu%g', ...
    N, R, b, beta, mutationRate);
fileName = ['results/Update_interval_learningAsymmetry' strrep(paramTag, '.', 'p') '.mat'];

save(fileName, 'asymmetryHistory');