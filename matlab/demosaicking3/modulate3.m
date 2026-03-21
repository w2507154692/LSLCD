function [m_c1,m_c2,m_c3] = modulate3(m,n,C1_loc,C2_loc,C3_loc)
m_c1 = cell(size(C1_loc,1),1);
m_c2 = cell(size(C2_loc,1),1);
m_c3 = cell(size(C3_loc,1),1);

y = 0:m-1; x = 0:n-1;
[X,Y] = meshgrid(x,y);
%% dm_c1
for ii = 1:length(m_c1)
    this_dm = C1_loc(ii,:);
    m_c1{ii} = coeff_modulated(this_dm(1),this_dm(2),X,Y);
end
%% dm_c2
for ii = 1:length(m_c2)
    this_dm = C2_loc(ii,:);
    m_c2{ii} = coeff_modulated(this_dm(1),this_dm(2),X,Y);
end
%% dm_c3
for ii = 1:length(m_c3)
    this_dm = C3_loc(ii,:);
    m_c3{ii} = coeff_modulated(this_dm(1),this_dm(2),X,Y);
end
end%function

function m = coeff_modulated(dx,dy,X,Y)
m = exp(2*pi*1i*(X*dx+Y*dy));
end