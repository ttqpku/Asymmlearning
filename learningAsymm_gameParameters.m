%% Generate the results in Fig. 5
clear; clc;

totalRounds = 100000;
repetitions = 100;
HValues = 50; % update interval
TValues = 1.1:0.2:4.9;
SValues = -0.9:0.2:2.9;

N = 20;
targetC = 0.9;
targetD = 0.1;
rewardR = 3; punishmentP = 1;
beta = 1; mutationRate = 0.05;
seed = 20261029;
tailFraction = 0.5;
modeNames = {'global', 'action'};
% global: A=(R+S+T+P)/4; action: C with (R+S)/2 and D with (T+P)/2



scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir)
scriptDir = pwd;
end
outputDir = fullfile(scriptDir,'results');
if ~exist(outputDir,'dir')
mkdir(outputDir);
end

assert(N>=2 && repetitions>=2);
assert(all(HValues>0) && all(mod(totalRounds,HValues)==0));
assert(all(totalRounds./HValues>=4));
assert(tailFraction>0 && tailFraction<=1);
assert(all(diff(SValues)>0) && all(diff(TValues)>0));
%% structured system
networkType = 'lattice'; % 'lattice' or 'BA' or 'complete'

networkData = load('data/lattice_k4_node20.mat');
adjacency = networkData.mAdj;

% Determine the population size from the loaded adjacency matrix
N = size(adjacency, 1);

% Set the output file path
datafileName = fullfile(outputDir, ...
    sprintf('learningAsymm_gameParameters_%s_N%d_reps%d_rounds%d.mat', ...
    networkType, N, repetitions, totalRounds));
assert(isequal(adjacency,adjacency.') && ~any(diag(adjacency)));
degree = sum(adjacency,2).';
assert(all(degree>0),'no isolated nodes');
[source,target]=find(adjacency);
source=source.'; target=target.';
numDirectedEdges=numel(source);
edgeLookup=sparse(source,target,1:numDirectedEdges,N,N);
reverseEdge=full(edgeLookup(sub2ind([N N],target,source)));
reverseEdge=reshape(reverseEdge,1,[]);
assert(all(reverseEdge(reverseEdge)==1:numDirectedEdges));

% edgeToAgent accumulates the reward from each directed edge
% to the source node that took the action
edgeToAgent=sparse(1:numDirectedEdges,source,ones(1,numDirectedEdges),numDirectedEdges,N);

neighbors=cell(N,1);
for i=1:N
neighbors{i}=find(adjacency(i,:));
end

nMode=numel(modeNames); nH=numel(HValues);
nS=numel(SValues); nT=numel(TValues);
shape=[nMode nH nS nT repetitions];
replicateAsymmetry=nan(shape); replicateCooperation=nan(shape);
replicateEtaC=nan(shape); replicateEtaD=nan(shape);
replicateFinal=nan(shape); replicateEarlyTail=nan(shape); replicateLateTail=nan(shape);
completed=false(nMode,nH,nS,nT);
repIndex=(1:repetitions)';

config=struct('totalRounds',totalRounds,'repetitions',repetitions,'HValues',HValues,...
 'N',N,'R',rewardR,'P',punishmentP,'SValues',SValues,'TValues',TValues,...
 'beta',beta,'mutationRate',mutationRate,'seed',seed,'tailFraction',tailFraction,...
 'networkType',networkType);

for mode=1:nMode
 for hi=1:nH
  H=HValues(hi); numUpdates=totalRounds/H;
  tailStart=floor((1-tailFraction)*numUpdates)+1;
  tailMid=floor((tailStart+numUpdates)/2);


  for si=1:nS
   S=SValues(si);
   for ti=1:nT
    T=TValues(ti);
    rng(seed+1000003*((si-1)*nT+ti-1)+7919*(hi-1),'twister');
    etaC=.5*ones(repetitions,N);
    etaD=.5*ones(repetitions,N);
    p=.5*ones(repetitions,numDirectedEdges);

    % Differences in the average learning rate in the final section
    tailSum  = zeros(repetitions,1); 
    coopSum  = zeros(repetitions,1);
    etaCSum  = zeros(repetitions,1); 
    etaDSum  = zeros(repetitions,1); 
    earlySum = zeros(repetitions,1); 
    lateSum  = zeros(repetitions,1); 
    for update=1:numUpdates
     score=zeros(repetitions,N);
     blockCooperation=zeros(repetitions,1);
     ec=etaC(:,source); ed=etaD(:,source);
     for roundIndex=1:H
      action=rand(repetitions,numDirectedEdges)<p; % true=C
      opponentAction=action(:,reverseEdge);
      reward=rewardR.*(action & opponentAction)+S.*(action & ~opponentAction)...
          +T.*(~action & opponentAction)+punishmentP.*(~action & ~opponentAction);
      if strcmp(modeNames{mode},'global')
       aspiration=(rewardR+S+T+punishmentP)/4;
      else
       aspiration=action.*((rewardR+S)/2)+(~action).*((T+punishmentP)/2);
      end
      positive=reward>aspiration; negative=reward<aspiration;
      % Remains unchanged when equal
      p=p+ec.*positive.*(targetC-p)+ed.*negative.*(targetD-p);
      score=score+reward*edgeToAgent;
      blockCooperation=blockCooperation+mean(action,2);
     end
     score=score./(H*degree);
     focal=randi(N,repetitions,1);
     roleModel=zeros(repetitions,1);
     for rep=1:repetitions
      nb=neighbors{focal(rep)};
      roleModel(rep)=nb(randi(numel(nb))); % role mode is selected from the focal player's neighbors
     end
     fi=sub2ind([repetitions N],repIndex,focal);
     mi=sub2ind([repetitions N],repIndex,roleModel);
     mutate=rand(repetitions,1)<mutationRate;
     probability=1./(1+exp(-beta*(score(mi)-score(fi))));
     imitate=~mutate & (rand(repetitions,1)<probability);
     etaC(fi(imitate))=etaC(mi(imitate));
     etaD(fi(imitate))=etaD(mi(imitate));
     etaC(fi(mutate))=.01+.98*rand(nnz(mutate),1);
     etaD(fi(mutate))=.01+.98*rand(nnz(mutate),1);
     % Imitation/mutation only alters the learning rate; the p values on all edges are retained.
     asymmetry=mean(etaC-etaD,2);
     if update>=tailStart
      tailSum=tailSum+asymmetry;
      coopSum=coopSum+blockCooperation/H;
      etaCSum=etaCSum+mean(etaC,2);
      etaDSum=etaDSum+mean(etaD,2);
      if update<=tailMid
        earlySum=earlySum+asymmetry;
      else
        lateSum=lateSum+asymmetry;
      end
     end
    end
    tailCount=numUpdates-tailStart+1;
    replicateAsymmetry(mode,hi,si,ti,:)=reshape(tailSum/tailCount,1,1,1,1,[]);
    replicateCooperation(mode,hi,si,ti,:)=reshape(coopSum/tailCount,1,1,1,1,[]);
    replicateEtaC(mode,hi,si,ti,:)=reshape(etaCSum/tailCount,1,1,1,1,[]);
    replicateEtaD(mode,hi,si,ti,:)=reshape(etaDSum/tailCount,1,1,1,1,[]);
    replicateFinal(mode,hi,si,ti,:)=reshape(asymmetry,1,1,1,1,[]);
    replicateEarlyTail(mode,hi,si,ti,:)=reshape(earlySum/(tailMid-tailStart+1),1,1,1,1,[]);
    replicateLateTail(mode,hi,si,ti,:)=reshape(lateSum/(numUpdates-tailMid),1,1,1,1,[]);
    completed(mode,hi,si,ti)=true;
    fprintf('%s | %s | H=%d S=%g T=%g completed\n',networkType,modeNames{mode},H,S,T);
   end
   % A checkpoint is saved after each line of S is completed
   save(datafileName,'config','modeNames','adjacency','degree','source','target',...
    'replicateAsymmetry','replicateCooperation','replicateEtaC','replicateEtaD',...
    'replicateFinal','replicateEarlyTail','replicateLateTail','completed','-v7.3');
  end
 end
end
fprintf('Saved: %s\n',datafileName);

