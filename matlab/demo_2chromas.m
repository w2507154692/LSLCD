% This file is for the CFAs that contain ony two different chromas
clear; clc; close all;
cfa_name = 'circ4'; % cfa name: 'bayer', 'honda', 'wang', 'circ4'
dataset_name = 'kodak';% chose dataset: 'kodak' or 'low_light'
%% Do not change the following codes
cfa_folder = 'CFAs';% folder of cfas
bounder_size = 0;% bounder size for computing cpsnr
result_folder = 'results';% folder for demosaicked images
output_folder = sprintf('%s//%s//%s',result_folder,dataset_name,cfa_name);
if ~exist('output_folder','dir')
    mkdir(output_folder);
end
%% load our designed cfa
load(sprintf('%s//cfa_%s.mat',cfa_folder,cfa_name));
%cfa.pcfa = bsxfun(@rdivide,cfa.pcfa,max(cfa.pcfa,[],3));
norm2_invM = norm(pinv(cfa.M),2);
fprintf('%s CFA: ||M^{-1}||_2 = %g\n',cfa_name,norm2_invM);
figure;imshow(cfa.pcfa,'InitialMagnification','fit'); 
title(sprintf('%s:%g',cfa_name,norm2_invM));
%% ground truth
addpath('demosaicking');
if strcmp(dataset_name,'kodak')
	img_gt = getdata('dataset\\kodak');
else
    img_gt = getdata_low('dataset\\low_light');
end
%% demosaicking
cpsnr = zeros(length(img_gt)+1,1);
for iImg = 1:length(img_gt)        
    % training filters on the remaining images
    this_train = img_gt;
    this_train(iImg) = [];% remove current image
    [hC1,hC2] = least_square(this_train,cfa);% training filters
    % mosaicking operation
    this_gt = img_gt{iImg}; % current to-be-demosaicked image  
    img_mosaicked = mosaick(this_gt,cfa.pcfa);% mosaicked image
    % demosaicking
    this_estimated = demosaick(img_mosaicked,cfa,hC1,hC2);
    % compute cpsnr
    cpsnr(iImg) = compute_cpsnr(this_estimated,this_gt,bounder_size); 
    % output
    fprintf('%d:cpsnr=%g\n',iImg,cpsnr(iImg));
    if strcmp(dataset_name,'kodak')
        imwrite(this_estimated,sprintf('%s\\kodim%2.2d.png',output_folder,iImg));
    else
        imwrite(this_estimated,sprintf('%s\\low%2.2d.png',output_folder,iImg));
    end%if   
end%iImg
cpsnr(end) = mean(cpsnr(1:end-1));
fprintf('Avg. CPSNR of %s CFA on the %s dataset:%g!\n',cfa_name,dataset_name,cpsnr(end));