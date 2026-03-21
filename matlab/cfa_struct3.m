function cfa = cfa_struct3(M,pcfa,FS)
% have 3 chromas
% FS.T = [1,0;0,3;0,2;0,3];
% FS.S = [0,0;0,1;0,0;0,0];% 标识当前位置是否是共轭
% FS.C = [1 1;1 1; 1 1; 1 1];

[r,c] = size(FS.T);% CFA size
cfa.M = M;
cfa.pcfa = pcfa;
%% FS.T: 2为C1， 3为C2
% FS.S: 1为共轭，0为非共轭
% FS.C: 为每个位置的系数
[y,x] = find(FS.T==2);% [row,col]
idx = sub2ind([r,c],y,x);
cfa.C1_loc = [(x-1)/c,(y-1)/r];% 每个位置的归一化后的坐标, (x,y)
cfa.C1_isconj = FS.S(idx);% 这个位置是否是共轭
cfa.C1_coeff = FS.C(idx);% 每个位置的系数

[y,x] = find(FS.T==3);% [row,col]
idx = sub2ind([r,c],y,x);
cfa.C2_loc = [(x-1)/c,(y-1)/r];% 每个位置的归一化后的坐标, (x,y)
cfa.C2_isconj = FS.S(idx);% 这个位置是否是共轭
cfa.C2_coeff = FS.C(idx);% 每个位置的系数

[y,x] = find(FS.T==4);% [row,col]
idx = sub2ind([r,c],y,x);
cfa.C3_loc = [(x-1)/c,(y-1)/r];% 每个位置的归一化后的坐标, (x,y)
cfa.C3_isconj = FS.S(idx);% 这个位置是否是共轭
cfa.C3_coeff = FS.C(idx);% 每个位置的系数

end