function img_mosaicked = mosaick(img,pcfa)
[r,c,~] = size(pcfa);
[rr,cc,~] = size(img);
r_ceil = ceil(rr/r);
c_ceil = ceil(cc/c);
cfa = repmat(pcfa,r_ceil,c_ceil);
cfa = cfa(1:rr,1:cc,:);
img_mosaicked = sum(double(img).*cfa,3);
end%function

