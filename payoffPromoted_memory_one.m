%% Payoff optimization against a system of hetergeneous opponents (Fig. 3c-f)
% One RL interacts separately with every opponent
% Optimize the sum of BOTH players' payoffs over all RL-opponent pairings
% TestStarTotal is the total per round; multiply by nRounds for match totals.
% TestPairMean divides this total by 2*numOpp for easier comparison.
% All rates start at .5
% learning target: 1 for cooperation, and 0 for defection
clear;clc;
scriptDir = fileparts(mfilename('fullpath'));

nRepeat=100;
nRounds=500;
runsPerOpponent=10;
testRunsPerOpponent=100;
%% Line-search and stopping parameters (dimensionless objective)
maxIter=100;                % Maximum attempted optimization iterations
h=.01;                     % Finite-difference parameter perturbation
alpha0=.05;                 % Initial line-search step in parameter space
backtrackFactor=.5;        % Multiply step by this factor after rejection
maxLS=20;                  % Maximum trial steps per iteration
armijoC=1e-4;              % Sufficient-increase coefficient
etaMin=1e-2;
etaMax=1;          % Feasible learning-rate interval
tolGrad=1e-3;              % Projected gradient of normalized objective
tolObjective=1e-3;         % 0.5% of payoff range
smallGainPatience=3;        % Stop after this many small accepted improvements
% U=(J-Jmin)/(Jmax-Jmin), J = total per-round payoff


games={'PD','SH','SD','HG'};
payoffs=[1, -0.50, 1.50, 0;  % game with strictly dominant defection
    1, -0.50, 0.15, 0;  % coordination game
   1.50,  1.20, 1.75, -0.50;  % anti-coordination game
    1,  0.60, 0.50, 0 ];  % game with strictly dominant cooperation
contexts={'memoryone_pool'};
numOpp=49;
aspirationMode='global';
initialRates=[.5 .5]; % Common initialization for trajectory plots

outfileName=fullfile(scriptDir,'results');
if ~exist(outfileName,'dir')
mkdir(outfileName);
end

names={'Symmetric','Asymmetric'};
traces=nan(numel(games),numel(contexts),nRepeat,2,maxIter+1,2); % for learning rates
% traces dimensions:
% 1st: Game type
% 2nd: Experimental context
% 3rd: Independent replicate
% 4th: Optimization scheme
%      1 = Symmetric optimization (eta_C = eta_D)
%      2 = Asymmetric optimization (eta_C and eta_D optimized independently)
% 5th: Optimization iteration (including the initial state, iteration 0)
% 6th: Learning-rate component (1 = eta_C, 2 = eta_D)


payoffTrace=nan(numel(games),numel(contexts),nRepeat,2,maxIter+1);
rows=cell(numel(games)*nRepeat*2,13);row=0;
for context=1 % One RL and numOpp random memory-one opponents
 for rep=1:nRepeat
  rng(181100+context*100+rep,'twister');
  pool=rand(numOpp,4);
  for game=1:numel(games)
   pay=payoffs(game,:);
   joint=[pay(1),mean(pay(2:3)),mean(pay(2:3)),pay(4)];
   payoffSpan=max(joint)-min(joint);
   totalPayoffSpan=2*numOpp*payoffSpan;
   for cls=1:2
    theta=initialRates;
    if cls==1
        theta(:)=mean(theta);
    end
    seed=100000+10000*context+100*game+rep;
    f=evaluate_rates(theta,pay,pool,runsPerOpponent,nRounds,seed,aspirationMode);
    evaluations=1;
    reason='iteration_limit';
    accepted=0;
    smallGains=0;
    traces(game,context,rep,cls,1,:)=reshape(theta,1,1,1,1,1,2);
    payoffTrace(game,context,rep,cls,1)=2*numOpp*f; % Iteration zero
    for iter=1:maxIter
     % Retain current value if stopped
     payoffTrace(game,context,rep,cls,iter+1)=2*numOpp*f; 
     traces(game,context,rep,cls,iter+1,:)=reshape(theta,1,1,1,1,1,2);
     
     if cls==2 % asymmetric
      candidates=repmat(theta,4,1);
      candidates(1,1)=min(etaMax,theta(1)+h);
      candidates(2,1)=max(etaMin,theta(1)-h);
      candidates(3,2)=min(etaMax,theta(2)+h);
      candidates(4,2)=max(etaMin,theta(2)-h);

      v=evaluate_rates(candidates,pay,pool,runsPerOpponent,nRounds,seed,aspirationMode);
      g=[(v(1)-v(2))/(candidates(1,1)-candidates(2,1)), ...
       (v(3)-v(4))/(candidates(3,2)-candidates(4,2))]; % gradient
      evaluations=evaluations+4;
     else % symmetric
      hi=min(etaMax,theta(1)+h);lo=max(etaMin,theta(1)-h);
      v=evaluate_rates([hi hi;lo lo],pay,pool,runsPerOpponent,nRounds,seed,aspirationMode);
      derivative=(v(1)-v(2))/(hi-lo);
      g=[derivative derivative]/2; % gradient
      evaluations=evaluations+2;
     end
     % Scale to the theoretical objective range, not the current payoff.
     % Dividing total-payoff gradients by totalPayoffSpan gives the same g.
     g=g/payoffSpan;
     % Projected gradient handles boundary solutions with outward gradients.
     projected=max(etaMin,min(etaMax,theta+g))-theta;
     if norm(projected)<tolGrad
        reason='projected_gradient_small';
        break;
     end
     direction=projected/norm(projected); % Normalized gradient
     alpha=alpha0;
     improved=false;
     oldF=f;
     %% Projected Armijo backtracking line search (ascent)
     for ls=1:maxLS
      proposal=max(etaMin,min(etaMax,theta+alpha*direction));
      displacement=proposal-theta;
      value=evaluate_rates(proposal,pay,pool,runsPerOpponent,nRounds,seed,aspirationMode);
      evaluations=evaluations+1;
      normalizedGain=(value-f)/payoffSpan;
      requiredGain=armijoC*dot(g,displacement);
      if normalizedGain>0 && normalizedGain>=requiredGain
       theta=proposal;
       f=value;
       improved=true;
       accepted=accepted+1;
       break;
      end
      alpha=alpha*backtrackFactor;
     end
     traces(game,context,rep,cls,iter+1,:)=reshape(theta,1,1,1,1,1,2);
     payoffTrace(game,context,rep,cls,iter+1)=2*numOpp*f;
     % A failed search is reported separately from numerical convergence.
     if ~improved
        reason='line_search_failed';
        break;
     end
     if (f-oldF)/payoffSpan<tolObjective
        smallGains=smallGains+1;
     else
        smallGains=0;
     end
     if smallGains>=smallGainPatience
        reason='small_objective_gain';
        break;
     end
    end
    % Store the last accepted point, including the final update.
    % Held endpoints are shown for plotting, not counted as more iterations.
    for k=2:maxIter+1
     if isnan(traces(game,context,rep,cls,k,1))
      traces(game,context,rep,cls,k,:)=reshape(theta,1,1,1,1,1,2);
     end
    end
    value=evaluate_rates(theta,pay,pool,testRunsPerOpponent,nRounds,seed+900000,aspirationMode);
    testTotal=2*numOpp*value;
    trainingTotal=2*numOpp*f;
    nOpp=numOpp;
    row=row+1;
    rows(row,:)={games{game},contexts{context},rep,names{cls},theta(1),theta(2), ...
      value,testTotal,trainingTotal,accepted,reason,theta(1)-theta(2),iter};
   end
  end
  fprintf('Completed rep: %d\n',rep);
 end
 
end
results=cell2table(rows,'VariableNames',{'Game','Context','Replicate','Class','EtaC','EtaD', ...
 'TestPairMean','TestTotal','TrainingTotal','AcceptedSteps','StopReason','Asymmetry','Iterations'});
assert(all(results.EtaC>=etaMin & results.EtaC<=etaMax));
assert(all(results.EtaD>=etaMin & results.EtaD<=etaMax));
save(fullfile(outfileName,'Payoff_optimization_memory_one.mat'),'results','traces','payoffTrace','games','payoffs','contexts','nRepeat','maxIter', ...
 'numOpp','nRounds','runsPerOpponent','testRunsPerOpponent','h','alpha0','etaMin','etaMax','aspirationMode','initialRates','tolGrad','tolObjective', ...
 'smallGainPatience','backtrackFactor','maxLS','armijoC');
writetable(results,fullfile(outfileName,'Payoff_optimization_results.xlsx'));
% Export only actual iterations, including the terminal unsuccessful attempt
traceRows=cell(numel(games)*nRepeat*2*(maxIter+1),6);nTrace=0;
for game=1:numel(games)
 for rep=1:nRepeat
  for cls=1:2
   values=reshape(payoffTrace(game,1,rep,cls,:),1,[]);
   valid=find(isfinite(values));
   assert(all(diff(values(valid))>=-1e-9));
   for k=valid
    nTrace=nTrace+1;
    traceRows(nTrace,:)={games{game},rep,names{cls},k-1,values(k),values(k)*nRounds};
   end
  end
 end
end
payoffTable=cell2table(traceRows(1:nTrace,:),'VariableNames', ...
 {'Game','Replicate','Class','Iteration','TrainingStarTotalPerRound','TrainingStarTotalAllRounds'});
writetable(payoffTable,fullfile(outfileName,'Payoff_optimization_trajectories.xlsx'));


function values=evaluate_rates(rates,pay,pool,runs,T,seed,mode)
% Multiplying by 2*numOpp gives the total per-round payoff
% A positive constant scaling preserves gradient direction and acceptance.
 rng(seed,'twister');n=size(rates,1);
 q=repelem(pool,runs,1);m=size(q,1);
 p=.5*ones(n,m);oldRL=zeros(n,m);oldOpp=oldRL;
 values=zeros(n,1);jointPay=[pay(1),mean(pay(2:3)),mean(pay(2:3)),pay(4)];
 for t=1:T
  if t==1
   opponentProbability=.5*ones(n,m);
  else
   % Memory-one probabilities use the opponent's own CC,CD,DC,DD order.
   state=1+2*oldOpp+oldRL;
   opponentProbability=zeros(n,m);
   for k=1:4
    opponentProbability=opponentProbability+(state==k).*q(:,k)';
   end
  end
  a=double(rand(1,m)>=p);b=double(rand(1,m)>=opponentProbability);
  outcome=1+2*a+b;
  reward=reshape(pay(outcome),n,m);
  aspiration=mean(pay);
  if strcmp(mode,'action')
   aspiration=(a==0)*mean(pay(1:2))+(a==1)*mean(pay(3:4));
  end
  p=p+(reward>aspiration).*rates(:,1).*(1-p) ...
     -(reward<aspiration).*rates(:,2).*p;
  values=values+mean(reshape(jointPay(outcome),n,m),2)/T;
  oldRL=a;oldOpp=b;
 end
end
