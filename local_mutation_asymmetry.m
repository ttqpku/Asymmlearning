function dx = local_mutation_asymmetry(t,x,N,beta,b,c)
global dx;
dx = zeros(2,1);

syms x1 x2
eta1 = x(1); % \eta_C for RL agent 1
eta2 = x(2); % \eta_D for RL agent 1
l1 = 0.9; % learning target for cooperation (RL agent 1)
l2 = 0.1; % learning target for defection (RL agent 1)

eta3 = x1;  % \eta_C for RL agent 2
eta4 = x2;  % \eta_D for RL agent 2
l3 = 0.9;   % learning target for cooperation (RL agent 2)
l4 = 0.1;   % learning target for defection (RL agent 2)

coeff2 = eta4 - eta3 + (eta3*(l3 - 1) - eta4*(l4 - 1))*(eta2 - 1) - (eta3*l3 - eta4*l4)*(eta1 - 1);
coeff1 = eta4*(eta2 - 1)*(l4 - 1) - eta4 - eta2*l2*(eta3*(l3 - 1) - eta4*(l4 - 1)) + eta1*l1*(eta3*l3 - eta4*l4) - eta4*l4*(eta1 - 1);
coeff0 = eta1*eta4*l1*l4 - eta2*eta4*l2*(l4 - 1);

coeff2_val = double(subs(coeff2,[x1,x2],[x(1),x(2)]));
coeff1_val = double(subs(coeff1,[x1,x2],[x(1),x(2)]));
coeff0_val = double(subs(coeff0,[x1,x2],[x(1),x(2)]));

tol = 1e-10;
if abs(coeff2_val) < tol
    coopRateRes = -coeff0/(coeff1 + eps);
else
    tmp = (-coeff1_val + sqrt(coeff1_val^2 - 4 * coeff2_val * coeff0_val))/(2 * coeff2_val);
    if tmp<0 || tmp>1
        coopRateRes = (-coeff1-(coeff1^2-4*coeff2*coeff0+ eps)^(1/2))/(2*coeff2);
    else
        coopRateRes = (-coeff1+(coeff1^2-4*coeff2*coeff0+ eps)^(1/2))/(2*coeff2);
    end
end
coopRateMut = (eta4*l4 + eta3*l3*coopRateRes - eta4*l4*coopRateRes)/(eta4 + eta3*coopRateRes - eta4*coopRateRes);

payoffRes = coopRateMut * b - coopRateRes * c;
payoffMut = coopRateRes * b - coopRateMut * c;

Ayx1 = diff(payoffMut,x1); Ayx2 = diff(payoffMut,x2);
Axy1 = diff(payoffRes,x1); Axy2 = diff(payoffRes,x2);
dx(1) = beta/(2*N)*((N-1)*real(double(subs(Ayx1,[x1,x2],[x(1),x(2)]))) - real(double(subs(Axy1,[x1,x2],[x(1),x(2)]))));
dx(2) = beta/(2*N)*((N-1)*real(double(subs(Ayx2,[x1,x2],[x(1),x(2)]))) - real(double(subs(Axy2,[x1,x2],[x(1),x(2)]))));


end
