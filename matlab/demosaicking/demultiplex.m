function img = demultiplex(f_l,f_c1,f_c2,M)
D = inv(M);
[m,n] = size(f_l);
img = zeros(m,n,3);
for k = 1:3
    img(:,:,k) = D(k,1)*f_l + D(k,2)*f_c1 + D(k,3)*f_c2;
end 

end%function

