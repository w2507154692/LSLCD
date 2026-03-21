clear; clc; close all;
addpath('demosaicking3');
cfa_name = 'huawei';
r = 4; c = 4;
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
cfa.pcfa = pcfa;
figure;imshow(cfa.pcfa,'InitialMagnification','fit'); 
save(sprintf('cfa_%s.mat',cfa_name),'cfa');
%%
img_gt = getdata('dataset\kodak');
img_size = size(img_gt{1});
fI = zeros(img_size(1:2));
for iImg = 1:length(img_gt)
    %% mosaicking
    img = img_gt{iImg};
    img_mosaicked = mosaick(img,pcfa);
    % figure(1);imshow(uint8(img_mosaicked));
    %% frequency strcuture
    fI = fI+abs(fftshift(fft2(img_mosaicked)));
%     fI = fI+abs(fft2(img_mosaicked));
end%iImg
% fI = fI/length(img_gt);
fI = fI./(fI+mean(fI(:)));
h2 = figure(2); imshow(fI);%image(fI*255);
axis('image'); axis square; axis off;
%colormap(gray(256));
% cut_border(h2,sprintf('frq_%s.png',cfa_name));
% print(h2,'-dpdf',sprintf('frq_%s.pdf',cfa_name));

