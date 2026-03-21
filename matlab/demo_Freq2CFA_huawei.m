function demo_Freq2CFA_huawei()
%% inverse IDFT
clear,clc;
syms R G B;
P = [R;G;B];
syms FL FC1 FC2 FC3;
%% huawei
M = [15,18,15;-3,0,3;-1,2,-1;3i,-6i,3i]/48;
T = M*P;
FL = T(1); FC1 = T(2); FC2 = T(3); FC3 = T(4);
F = [FL,   FC1,    FC2,  FC1
     -1i*FC1,-FC3,-1i*FC1, -FC3
     -FC2,  -FC1,  -FC2,  -FC1
     1i*FC1,  FC3, 1i*FC1,  FC3];
FS.T = [1,2,3,2;2,4,2,4;3,2,3,2;2,4,2,4];% %标识当前位置的色度关系
FS.S = [0,0,0,0;0,0,0,0;0,0,0,0;0,0,0,0];% 标识当前位置是否是共轭
FS.C = [1 1 1 1;-1i -1 -1i -1; -1 -1 -1 -1; 1i 1 1i 1];%标识当前位置的系数
% FS.T: 1为L, 2为C1， 3为C2, 4为C3
% FS.S: 1为共轭，0为非共轭
% FS.C: 为每个位置的系数
%%
zero_thresh = 1e-6;
[r,c] = size(F);
W = cell(r,c);% weights
for dx = 1:c
    for dy = 1:r
        y = (0:r-1)';
        T = zeros(r,c);
        for x = 1:c
            Tvec = exp(2*pi*1i*((dx-1)/c*(x-1)+(dy-1)/r*y));            
            T(:,x) = Tvec;
        end               
        W{dy,dx} = T;        
    end%dy
end%dx
%% CFA
CFA = zeros(r,c,3);
for ii = 1:c
    for jj = 1:r        
        this_CFA = W{jj,ii}.*F;
        this_CFA = sum(this_CFA(:));
        for kk = 1:3
            CFA(jj,ii,kk) = get_RGB_coef(this_CFA,P(kk),P);
            CFA(jj,ii,kk) = thresh(CFA(jj,ii,kk),zero_thresh);
        end        
    end
end
disp(CFA);
CFA3 = sum(CFA,3);
CFA3 = thresh(CFA3,zero_thresh);

end

function f = get_RGB_coef(f,var,all_syms)
rest_syms = all_syms(all_syms ~= var);
for ii = 1:length(rest_syms)
    f = subs(f,rest_syms(ii),0);
end
f = double(subs(f,var,1));

end



function x = thresh(x,epsilon)
x = real(x).*(~(abs(real(x))<epsilon))+1i*imag(x).*(~(abs(imag(x))<epsilon));
end