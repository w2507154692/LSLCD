% 该脚本用于处理包含三种色度分量的 CFA 模式
clear; clc; close all;
cfa_name = 'ours3'; % CFA 名称，可选如 kumar 或 compton
dataset_name = 'kodak';% 数据集名称，可选 kodak 或 low_light
%% 以下为通用流程配置参数
cfa_folder = 'CFAs';% 存放 CFA 模板文件的文件夹
bounder_size = 0;% 计算 CPSNR 时忽略的边界宽度
result_folder = 'results';% 去马赛克结果图像的保存目录
output_folder = sprintf('%s//%s//%s',result_folder,dataset_name,cfa_name);
if ~exist('output_folder','dir')
    mkdir(output_folder);
end
%% 载入设计好的 CFA 模型
load(sprintf('%s//cfa_%s.mat',cfa_folder,cfa_name));
norm2_invM = norm(pinv(cfa.M),2);
fprintf('%s CFA: ||M^{-1}||_2 = %g\n',cfa_name,norm2_invM);
figure;imshow(cfa.pcfa,'InitialMagnification','fit'); 
title(sprintf('%s:%g',cfa_name,norm2_invM));
%% 读取真值图像数据
addpath('demosaicking3');
if strcmp(dataset_name,'kodak')
	img_gt = getdata('dataset\\kodak');
else
    img_gt = getdata_low('dataset\\low_light');
end

%% 对数据集中的每张图像执行留一法训练与去马赛克重建
cpsnr = zeros(length(img_gt)+1,1);
for iImg = 1:length(img_gt)          
    % 使用除当前图像之外的其余样本训练重建滤波器
    this_train = img_gt;
    this_train(iImg) = [];% 将当前待测试图像从训练集中移除
    [hC1,hC2,hC3] = least_square3(this_train,cfa);

    % 对当前真值图像施加 CFA 采样，生成马赛克观测图像
    this_gt = img_gt{iImg}; % 当前待去马赛克重建的真值图像
    img_mosaicked = mosaick(this_gt,cfa.pcfa);% 由真值图像生成的马赛克图像

    % 利用训练得到的滤波器执行去马赛克重建
    this_estimated = demosaick3(img_mosaicked,cfa,hC1,hC2,hC3);

    % 计算当前重建结果相对于真值图像的 CPSNR 指标
    cpsnr(iImg) = compute_cpsnr(this_estimated,this_gt,bounder_size); 

    % 输出当前图像的重建性能，并按数据集命名规则保存结果
    fprintf('%d:cpsnr=%g\n',iImg,cpsnr(iImg));
    if strcmp(dataset_name,'kodak')
        imwrite(this_estimated,sprintf('%s\\kodim%2.2d.png',output_folder,iImg));
    else
        imwrite(this_estimated,sprintf('%s\\low%2.2d.png',output_folder,iImg));
    end% 判断当前数据集类型并保存对应文件名
end% 遍历数据集中的全部测试图像

% 将最后一个元素用于记录整组图像的平均 CPSNR
cpsnr(end) = mean(cpsnr(1:end-1));
fprintf('Avg. CPSNR of %s CFA  on the %s dataset:%g!\n',cfa_name,dataset_name,cpsnr(end));