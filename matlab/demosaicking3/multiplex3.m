function [f_l,f_c1,f_c2,f_c3] = multiplex3(img,M)
img = double(img);
f_l = M(1,1)*img(:,:,1)+ M(1,2)*img(:,:,2)+ M(1,3)*img(:,:,3);
f_c1 = M(2,1)*img(:,:,1)+ M(2,2)*img(:,:,2)+ M(2,3)*img(:,:,3);
f_c2 = M(3,1)*img(:,:,1)+ M(3,2)*img(:,:,2)+ M(3,3)*img(:,:,3);
f_c3 = M(4,1)*img(:,:,1)+ M(4,2)*img(:,:,2)+ M(4,3)*img(:,:,3);
end%function

