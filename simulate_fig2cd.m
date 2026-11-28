% Simulate and plot the results used in Fig. 2c, d.
% Player 1: RL agent
% Player 2: reactive agent using anti-tit-for-tat (ATFT)

clear all
rng(1,'twister'); % Fixed seed for reproducible runs of this serial script.

% Parameters used by the original plotting file.
eta = [0.3 0.3; 0.7 0.7; 0.3 0.7; 0.7 0.3]; % Each row: [eta_C eta_D].
p0 = 1; % Initial RL cooperation probability; inferred from plotted filenames.
q0 = 1; % Initial ATFT cooperation probability; inferred from plotted filenames.
nRound = 5e3;
nRepeat = 1e5; % Full runs are computationally intensive; reduce for a quick check.
qC = 0; % ATFT defects after the RL agent cooperates.
qD = 1; % ATFT cooperates after the RL agent defects.

outputDir = fullfile(fileparts(mfilename('fullpath')),'results');
if ~exist(outputDir,'dir')
    mkdir(outputDir);
end

for k = 1:size(eta,1)
    eta1 = eta(k,1);
    eta2 = eta(k,2);
    % Accumulate histories instead of storing nRepeat-by-nRound matrices.
    p1coopRateHist = zeros(1,nRound);
    p2coopRateHist = zeros(1,nRound);

    for re = 1:nRepeat
        historyP1re =  zeros(1,nRound);
        historyP2re =  zeros(1,nRound);

        mixedActionProb = p0;
        if rand() < mixedActionProb
            historyP1re(1) = 1;
        else
            historyP1re(1) = 0;
        end

        if rand() < q0
            historyP2re(1) = 1;
        else
            historyP2re(1) = 0;
        end

        % Both agents respond to the other agent's previous-round action.
        for i = 2:nRound
            if historyP2re(i-1) == 1
                mixedActionProb = (1-eta1) * mixedActionProb + eta1;
            else
                mixedActionProb = (1-eta2) * mixedActionProb;
            end

            if rand() < mixedActionProb
                historyP1re(i) = 1;
            else
                historyP1re(i) = 0;
            end
            if historyP1re(i-1) == 1
                if rand() < qC
                    historyP2re(i) = 1;
                else
                    historyP2re(i) = 0;
                end
            else
                if rand() < qD
                    historyP2re(i) = 1;
                else
                    historyP2re(i) = 0;
                end
            end
        end
        p1coopRateHist = p1coopRateHist + historyP1re;
        p2coopRateHist = p2coopRateHist + historyP2re;
        if mod(re,10000) == 0
            fprintf('Parameter set %d/4: %d/%d repeats completed\n',k,re,nRepeat);
        end
    end
    p1coopRateHist = p1coopRateHist/nRepeat;
    p2coopRateHist = p2coopRateHist/nRepeat;
    % Save both agents' mean cooperation histories and simulation parameters.
    randomSeed = 1;
    save(fullfile(outputDir,sprintf('Fig2cd_ATFT_etaC_%g_etaD_%g.mat',eta1,eta2)), ...
        'p1coopRateHist','p2coopRateHist','eta1','eta2','p0','q0', ...
        'qC','qD','nRound','nRepeat','randomSeed');

    figure(k)
    clf
    plot(p1coopRateHist(1:min(1000,nRound)),'Color',[185  75  73]/255,'LineWidth',0.9);
    hold on 
    plot(p2coopRateHist(1:min(1000,nRound)),'Color',[133 137 144]/255,'LineWidth',0.9);
    hold on
    yline(0.5,'--','Color',[0.6, 0.6, 0.6],'LineWidth',0.6);
    set(gca,'XScale', 'log');
    set(gca, 'Box', 'on', ...                                         % box
             'XGrid', 'off', 'YGrid', 'off', ...                      % Grid: off
             'TickDir', 'in', 'TickLength', [.015 .015], ...          % Ticks
             'XMinorTick', 'off', 'YMinorTick', 'off', ...            % MinorTicks: off
             'FontName', 'arial', ...                                 % font
             'FontSize', 10)                                          % fontsize
    set(gcf, 'Position', [200 200 140 100]); 
    xlim([0.9,1200]);
    ylim([-0.02,1.02]);
    set(gca,'ytick',0:0.5:1);
    set(gca,'xtick',[1e0,1e1,1e2,1e3]);
    ax = gca;
    ax.YColor = [0, 0, 0]; 
    ax.XColor = [0, 0, 0]; 
    ax.LineWidth = 0.6; 
    box off
end
