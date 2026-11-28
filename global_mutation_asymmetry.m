% GLOBAL_MUTATION_ASYMMETRY
% Simulate global mutation of RL learning rates and plot their distributions.
% eta_C and eta_D are learning rates following cooperation and defection.
% lC and lD are the corresponding target cooperation probabilities.
% Each mutation proposes two independent Uniform(0,1) learning rates.
% A mutant replaces the resident with the original fixation probability.
% Generate and plot the results in Fig. 4a
clearvars;
clc;
rng(1,'twister'); % Reproducible serial simulation.
assert(exist('ksdensity','file') == 2, ...
    'This script requires ksdensity from Statistics and Machine Learning Toolbox.');

%% Simulation parameters
N = 100;              % Population size.
beta = 1;             % Selection intensity.
b = 2;                % Cooperation benefit.
c = 1;                % Cooperation cost.
nGen = 1e4;           % Recorded states per independent simulation.
nIt = 1e3;            % Number of independent simulations.
lC = 0.9;             % learning target following opponent cooperation.
lD = 0.1;             % learning target following opponent defection.


assert(N >= 2 && N == fix(N));
assert(nGen >= 2 && nGen == fix(nGen) && nIt >= 1 && nIt == fix(nIt));
assert(isfinite(beta) && beta >= 0 && isfinite(b) && isfinite(c) && b > c && c > 0);
assert(all([lC lD] >= 0 & [lC lD] <= 1));


coopS = zeros(nIt,nGen);
strategyEvolS = cell(1,nIt);
for i=1:nIt 
% Running nIt independent simulations of the dynamics and averaging over the outcomes
[coop,strategyEvol] = EvolProc_eta1eta2(beta,nGen,b,c,N,lC,lD);
coopS(i,:) = coop;
strategyEvolS{i} = strategyEvol;
disp(['i: ', num2str(i)]);
end

%% Prepare pooled distributions and plot
% Figure 1: joint probability mass of eta_C and eta_D on a 20-by-20 grid.
% Figures 2 and 3: reflected kernel densities of eta_C and eta_D.
% Figure 4: reflected kernel density of absolute asymmetry |eta_C - eta_D|.
x = [];
y = [];
for i =1:length(strategyEvolS)
    strategyEvol = strategyEvolS{i};
    x = [x;strategyEvol(:,1)];
    y = [y;strategyEvol(:,2)];
end

xRange = [0, 1];     
yRange = [0, 1];      
nGridX = 20;        
nGridY = 20;        
showZeroDensity = false;   

dotSizeMin = 5;      
dotSizeMax = 20; 
tol = 1e-6;

valid = isfinite(x) & isfinite(y);
x = x(valid);
y = y(valid);
validRange = x >= xRange(1) & x <= xRange(2) & ...
             y >= yRange(1) & y <= yRange(2);
x = x(validRange);
y = y(validRange);


xEdges = linspace(xRange(1), xRange(2), nGridX + 1);
yEdges = linspace(yRange(1), yRange(2), nGridY + 1);
density = histcounts2(x, y, xEdges, yEdges);
density = density / sum(density(:));
xCenters = (xEdges(1:end-1) + xEdges(2:end)) / 2;
yCenters = (yEdges(1:end-1) + yEdges(2:end)) / 2;
[Xc, Yc] = ndgrid(xCenters, yCenters);

Xplot = Xc(:);
Yplot = Yc(:);
Dplot = density(:);

if ~showZeroDensity
    idx = Dplot > 0;
    Xplot = Xplot(idx);
    Yplot = Yplot(idx);
    Dplot = Dplot(idx);
end

if isempty(Dplot)
    error('No data point.');
end

if max(Dplot) > min(Dplot)
    pointSize = dotSizeMin + ...
        (Dplot - min(Dplot)) / (max(Dplot) - min(Dplot)) ...
        * (dotSizeMax - dotSizeMin);
else
    pointSize = dotSizeMin * ones(size(Dplot));
end

nColor = 256;
cmap = [ ...
    ones(nColor,1), ...
    linspace(1,0.15,nColor)', ...
    linspace(1,0.15,nColor)' ];

figure(1);
scatter(Xplot, Yplot, pointSize, Dplot, 'filled');
xlim(xRange);
ylim(yRange);
axis square;
colormap(cmap);

if max(Dplot) > 0
    clim([0, max(Dplot)]);
end

cb = colorbar;
cb.Label.String = 'Probability mass';

hold on;
plot([max(xRange(1), yRange(1)), min(xRange(2), yRange(2))], ...
     [max(xRange(1), yRange(1)), min(xRange(2), yRange(2))], ...
     '--',...
     'Color', [0.6, 0.6, 0.6],...
     'LineWidth', 0.4);
hold off;
colorbar off
box on;
set(gcf, 'Position', [200 200 170 170]);
xlim([0,1]);
ylim([0,1]);
set(gca,'ytick',0:0.5:1);
set(gca,'xtick',0:0.5:1);
ax = gca;
ax.TickDir = 'in'; 
ax.TickLength = [0.01, 0.01]; 
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 




figure(2); hold on;
[f,xi] = ksdensity(x, ...
    'Support',[-tol,1+tol], ...
    'BoundaryCorrection','reflection');

xi = xi(:)';
f  = f(:)';
redColor  = [0.78, 0.16, 0.17];
fillColor = [0.94, 0.76, 0.75];
fill([xi, fliplr(xi)], ...
     [f, zeros(size(f))], ...
     fillColor, ...   
     'FaceAlpha',0.55, ...
     'EdgeColor','none');
plot(xi,f, ...
    'Color',redColor, ...
    'LineWidth',0.8);
hold off;
xlim([-0.01,1.01]);
ylim([0,1.1*max(f)]);
box on;
set(gcf, 'Position', [200 200 170 50]);
set(gca,'xtick',0:0.5:1);
ax = gca;
ax.TickDir = 'in'; 
ax.TickLength = [0.01, 0.01]; 
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 




figure(3); hold on;
[fy,yValue] = ksdensity(y, ...
    'Support',[-tol,1+tol], ...
    'BoundaryCorrection','reflection');

fy     = fy(:)';
yValue = yValue(:)';
fill([zeros(size(fy)), fliplr(fy)], ...
     [yValue, fliplr(yValue)], ...
     fillColor, ...
     'FaceAlpha',0.55, ...
     'EdgeColor','none');
plot(fy,yValue, ...
    'Color',redColor, ...
    'LineWidth',0.8);
hold off;
xlim([0,1.1*max(fy)]);
ylim([-0.01,1.01]);
box on;
set(gcf, 'Position', [200 200 30 162]);
set(gca,'ytick','');
ax = gca;
ax.TickDir = 'in'; 
ax.TickLength = [0.01, 0.01]; 
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 






figure(4); hold on;
asymmetry = abs(x-y);

[fA,A] = ksdensity(asymmetry, ...
    'Support',[-tol,1+tol], ...
    'BoundaryCorrection','reflection');

A  = A(:)';
fA = fA(:)';

blueColor = [84, 98, 148] / 255;   
fillColor = [199, 201, 219] / 255;    

fill([A, fliplr(A)], ...
     [fA, zeros(size(fA))], ...
     fillColor, ...
     'FaceAlpha',0.55, ...
     'EdgeColor','none');
plot(A,fA, ...
    'Color',blueColor, ...
    'LineWidth',0.8);
hold off;

xlim([-0.01,1.01]);
ylim([0,1.1*max(fA)]);

box on;
set(gcf, 'Position', [200 200 220 70]);
set(gca,'xtick',0:0.5:1);
ax = gca;
ax.TickDir = 'in'; 
ax.TickLength = [0.01, 0.01]; 
ax.YColor = [0, 0, 0]; 
ax.XColor = [0, 0, 0]; 
ax.LineWidth = 0.6; 


