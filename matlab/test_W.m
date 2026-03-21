clear,clc,close all hidden;
addpath('demosaicking');
img_gt = getdata('dataset\\kodak');
freq = zeros(size(img_gt{1},1),size(img_gt{1},2));
for ii = 1:length(img_gt)
    im = img_gt{ii};
    im = double(im2gray(im))/255;
    [row,col] = size(im);
    % Bayer CFA
    C = [0,1;1,0];
    C = repmat(C,row/2,col/2);
    raw = C.*im;
    fI = abs(fftshift(fft2(raw)));
    fI = fI./(fI+mean(fI(:)));
    %fI = fI/length(img_gt); 
    freq = freq+fI/length(img_gt);
end
freq = freq/max(freq(:));
figure(1);image(freq*255);colormap(gray(256));
axis('image'); axis square; axis off;