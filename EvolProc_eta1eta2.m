function [coop,strategyEvol]=EvolProc_eta1eta2(beta,nGen,b,c,N,lC,lD)
strategyEvol = zeros(nGen,2); % strategy tuple: (eta1,eta2) 
coop = zeros(1,nGen);

p0 = rand();
strategyEvol(1,:) = [p0,p0]; % start from symmetric rate


for i = 2:nGen
resident = strategyEvol(i-1,:);
mutant = rand(1,2);
alpha=zeros(1,N-1);
for j=1:N-1 % j.. Number of mutants in the population
    coopRate = getcoopRate(mutant,resident,lC,lD);
    payoff1 = coopRate(2) * b - coopRate(1) * c;
    payoff2 = coopRate(1) * b - coopRate(2) * c;
    coopRate1_self = getcoopRate(mutant,mutant,lC,lD);
    coopRate2_self = getcoopRate(resident,resident,lC,lD);
    payoff1_self = coopRate1_self(1) * (b-c);
    payoff2_self = coopRate2_self(1) * (b-c);
    pi1=(j-1)/(N-1)*payoff1_self+(N-j)/(N-1)*payoff1; % Payoff mutant
    pi2=j/(N-1)*payoff2+(N-j-1)/(N-1)*payoff2_self; % Payoff resident 
    alpha(j)=exp(-beta*(pi1-pi2));
end
Rho=1/(1+sum(cumprod(alpha)));

if rand() < Rho
    strategyEvol(i,:) = mutant;
else
    strategyEvol(i,:) = resident;
end
end
end

function coopRate = getcoopRate(S1,S2,lC,lD)
% S1: mutant; S2: resident
% return the average cooperation rate of S1 and S2
eta1 = S1(1);
eta2 = S1(2);
l1 = lC;
l2 = lD;

eta3 = S2(1);
eta4 = S2(2);
l3 = lC;
l4 = lD;

coeff2 = eta4 - eta3 + (eta3*(l3 - 1) - eta4*(l4 - 1))*(eta2 - 1) - (eta3*l3 - eta4*l4)*(eta1 - 1);
coeff1 = eta4*(eta2 - 1)*(l4 - 1) - eta4 - eta2*l2*(eta3*(l3 - 1) - eta4*(l4 - 1)) + eta1*l1*(eta3*l3 - eta4*l4) - eta4*l4*(eta1 - 1);
coeff0 = eta1*eta4*l1*l4 - eta2*eta4*l2*(l4 - 1);
tol = 1e-10; 
if abs(coeff2) < tol
    coopRate1 = -coeff0/coeff1;
else
    tmp = (-coeff1+sqrt(coeff1^2-4*coeff2*coeff0))/(2*coeff2);
    if tmp<=0 || tmp>=1
        tmp = (-coeff1-sqrt(coeff1^2-4*coeff2*coeff0))/(2*coeff2);
    end
    coopRate1 = tmp;
end
coopRate2 = (eta4*l4 + eta3*l3*coopRate1 - eta4*l4*coopRate1)/(eta4 + eta3*coopRate1 - eta4*coopRate1);
coopRate = [coopRate1,coopRate2];
end