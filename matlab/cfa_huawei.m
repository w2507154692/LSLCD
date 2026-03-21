clear; clc; close all;
%% Frequency structure
% kodak
cfa_name = 'huawei';
r = 4; c = 4;
FS.T = [1,2,3,2;2,4,2,4;3,2,3,2;2,4,2,4];
FS.S = [0,0,0,0;0,0,0,0;0,0,0,0;0,0,0,0];
FS.C = [1 1 1 1;-1i -1 -1i -1; -1 -1 -1 -1; 1i 1 1i 1];
M = [15,18,15;-3,0,3;-1,2,-1;3i,-6i,3i]/48;

pcfa(:,:,1) = [1/3,1/3,1/3,1/3
       0,1/3,0,1/3
       1/3,1/3,1/3,1/3
       0,1/3,1,1/3];
pcfa(:,:,2) = [1/3,1/3,1/3,1/3
       0,1/3,1,1/3
       1/3,1/3,1/3,1/3
       1,1/3,0,1/3];
pcfa(:,:,3) = [1/3,1/3,1/3,1/3
       1,1/3,0,1/3
       1/3,1/3,1/3,1/3
       0,1/3,0,1/3];
figure;imshow(pcfa,'InitialMagnification','fit'); 
%% cfa design
% cfa = cfa_struct3(M,pcfa,FS);
% save(sprintf('cfa_%s.mat',cfa_name),'cfa');
