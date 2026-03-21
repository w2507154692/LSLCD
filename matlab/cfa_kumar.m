clear; clc; close all;
%% Frequency structure
% 这是 Kodak CFA
cfa_name = 'kumar';
r = 4; c = 4;
FS.T = [1,4,0,4; 4,3,4,0; 0,4,2,4; 4,0,4,3];%标识当前位置的色度关系
FS.S = [0,1,0,0; 1,1,0,0; 0,0,0,1; 0,0,1,0];% 标识当前位置是否是共轭
FS.C = [1,1,1,1; -1,1,1,1; 1,-1,1,-1; -1,1,1,1];%标识当前位置的系数
M = [14 20 14; 2 -4 2; -6i 12i -6i; -3-3i 0 3+3i]/48;
pcfa_w = [1/3 0 1/3 0;
          0 1/3 0 1/3;
          1/3 0 1/3 0;
          0 1/3 0 1/3];
pcfa(:,:,1) = [1/3 0 1/3 1;
               0 1/3 1 1/3;
               1/3 0 1/3 0;
               0 1/3 0 1/3];
pcfa(:,:,2) = [1/3 1 1/3 0;
               1 1/3 0 1/3;
               1/3 0 1/3 1;
               0 1/3 1 1/3];
pcfa(:,:,3) = [1/3 0 1/3 0;
               0 1/3 0 1/3;
               1/3 1 1/3 0;
               1 1/3 0 1/3];
figure;imshow(pcfa,'InitialMagnification','fit'); 
%% cfa design
addpath('CFA_struct');
cfa = cfa_struct3(M,pcfa,FS);
save(sprintf('cfa_%s.mat',cfa_name),'cfa');
