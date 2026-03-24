clear; clc; close all;
%% Frequency structure
% 这是 Sony CFA
cfa_name = 'sony';
r = 4; c = 4;
FS.T = [1, 0, 2, 0;
        0, 3, 0, 4;
        2, 0, 5, 0;
        0, 4, 0, 3]
FS.S = [0, 0, 0, 0;
        0, 0, 0, 0;
        0, 0, 0, 0;
        0, 0, 0, 0;]
FS.C = [1, 0, 1, 0;
        0, 1, 0, 1;
        -1, 0, 1, 0;
        0, -1, 0, -1;]
M = [7 10 7;
     -3 0 3;
     -3i 6i -3i;
     3i 0 -3i;
     1 -2 1;]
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
