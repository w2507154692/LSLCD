function img_estimated = demosaick(img_mosaicked,cfa,hC1,hC2)
M = cfa.M;
C1_loc = cfa.C1_loc;
C2_loc = cfa.C2_loc;
%% filter the CFA image with the filters hC1 and hC2
noRedudant1 = length(hC1);
C1mhat = cell(noRedudant1,1);
for ii = 1:noRedudant1
    C1mhat{ii} = conv2(img_mosaicked,hC1{ii},'same');
end%ii
noRedudant2 = length(hC2);
C2mhat = cell(noRedudant2,1);
for ii = 1:noRedudant2
    C2mhat{ii} = conv2(img_mosaicked,hC2{ii},'same');
end%ii
%% modulation function
[m,n] = size(img_mosaicked);
[m_c1,m_c2] = modulate(m,n,C1_loc,C2_loc);
%% 解调和系数
C1hat = cell(noRedudant1,1);
for ii = 1:noRedudant1
    C1hat{ii} = (C1mhat{ii}.*m_c1{ii})/cfa.C1_coeff(ii);
end%ii
C2hat = cell(noRedudant2,1);
for ii = 1:noRedudant2
    C2hat{ii} = (C2mhat{ii}.*m_c2{ii})/cfa.C2_coeff(ii);
end%ii
%% 共轭
for ii = 1:noRedudant1
    if cfa.C1_isconj(ii)
        C1hat{ii} = conj(C1hat{ii});
    end
end%ii
for ii = 1:noRedudant2
    if cfa.C2_isconj(ii)
        C2hat{ii} = conj(C2hat{ii});
    end
end%ii
%*******************************************************
% 需要重要处理的部分！！！
%% 平均加权得到C1和C2，如果再学习一个filter来合并不同的估计，结果可能会更好
C1 = zeros(size(C1hat{1}));
for ii = 1:noRedudant1
    C1 = C1+C1hat{ii}/noRedudant1;
end
C2 = zeros(size(C2hat{1}));
for ii = 1:noRedudant2
    C2 = C2+C2hat{ii}/noRedudant2;
end
%% 这个是为什么？一定要搞清楚！！！
% 如果包含共轭，则C1和C2才起作用，否则，C1和C2就是实数
C1 = conj(C1);
C2 = conj(C2);
%*******************************************************

%% estimate L, 从masaicked image中减去 调试后的估计得到的C1和C2
non_L = zeros(size(C1hat{1}));
% C1
C1m = cell(noRedudant1,1);
% conj or not：是否包含共轭
for ii = 1:noRedudant1
    if cfa.C1_isconj(ii)
         C1m{ii} = conj(C1);
    else
        C1m{ii} = C1;
    end        
end%ii    
% modulation: 调制
for ii = 1:noRedudant1
    non_L = non_L+(C1m{ii}.*m_c1{ii})*cfa.C1_coeff(ii);  
end%ii

% C2
C2m = cell(noRedudant2,1);
% conj or not：是否包含共轭
for ii = 1:noRedudant2
    if cfa.C2_isconj(ii)
         C2m{ii} = conj(C2);
    else
        C2m{ii} = C2;
    end        
end%ii    
% modulation: 调制
for ii = 1:noRedudant2
    non_L = non_L+(C2m{ii}.*m_c2{ii})*cfa.C2_coeff(ii);  
end%ii   
L = img_mosaicked-non_L;
%% demultiplex
img_estimated = demultiplex(L,C1,C2,M);
img_estimated = real(img_estimated);
img_estimated = uint8(img_estimated);

end

