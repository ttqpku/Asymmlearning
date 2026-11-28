%% Generate the results in Fig. 4b
clear all
b = 2;
c = 1;
N = 100;
beta = 1;

x0 = [0.0895, 0.1990,0.3482, 0.4825, 0.5373, 0.4179, 0.2985,...
    0.1393, 0.2, 0.4, 0.6, 0.8, 0.99, 0.9, 0.6;
    0.1791, 0.3930, 0.6616, 0.9303, 0.9651, 0.7661, 0.4925,...
    0.2338,0.01, 0.01, 0.01, 0.01, 0.3, 0.99, 0.99];

xdata_cell = cell(1,size(x0,2));
ydata_cell = cell(1,size(x0,2));


for i = 1:size(x0,2)
    tspan=0:0.01:50;
    options=odeset('events',@events_fun);
    % Compute the most probable path under local mutation
    % from the i-th initial condition.
    [t,y]=ode45(@(t,y) local_mutation_asymmetry(t,y,N,beta,b,c),tspan,x0(:,i),options);
    
    % Evolution of eta_C and eta_D along the most probable path.
    xdata = y(:,1);  % eta_C trajectory at the returned time points t.
    ydata = y(:,2);  % eta_D trajectory at the returned time points t.

    % Store the trajectory components for each initial condition.
    xdata_cell{i} = xdata;
    ydata_cell{i} = ydata;
    disp(['i: ', num2str(i)]);
end

