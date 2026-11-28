function [value,isterminal,direction] = events_fun(t,y)
global dx;
value1 = sum(abs(dx(:))) - 0.0001; 
value2 = min([y; 1 - y]);
value = min(value1, value2);
isterminal= 1;
direction = 0;
end