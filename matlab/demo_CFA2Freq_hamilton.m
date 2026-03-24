function demo_CFA2Freq_hamilton()
% 将 Hmailton CFA 空间排列转换为对应的频域结构表示
clear,clc;
C_R = [1, 1/3, 1, 1/3, 0, 1/3, 0, 1/3
       1/3, 1, 1/3, 1, 1/3, 0, 1/3, 0
       1, 1/3, 1, 1/3, 0, 1/3, 0, 1/3
       1/3, 1, 1/3, 1, 1/3, 0, 1/3, 0
       0, 1/3, 0, 1/3, 0, 1/3, 0, 1/3
       1/3, 0, 1/3, 0, 1/3, 0, 1/3, 0
       0, 1/3, 0, 1/3, 0, 1/3, 0, 1/3
       1/3, 0, 1/3, 0, 1/3, 0, 1/3, 0];
C_G = [0, 1/3, 0, 1/3, 1, 1/3, 1, 1/3
       1/3, 0, 1/3, 0, 1/3, 1, 1/3, 1
       0, 1/3, 0, 1/3, 1, 1/3, 1, 1/3
       1/3, 0, 1/3, 0, 1/3, 1, 1/3, 1
       1, 1/3, 1, 1/3, 0, 1/3, 0, 1/3
       1/3, 1, 1/3, 1, 1/3, 0, 1/3, 0
       1, 1/3, 1, 1/3, 0, 1/3, 0, 1/3
       1/3, 1, 1/3, 1, 1/3, 0, 1/3, 0];
C_B = [0, 1/3, 0, 1/3, 0, 1/3, 0, 1/3
       1/3, 0, 1/3, 0, 1/3, 0, 1/3, 0
       0, 1/3, 0, 1/3, 0, 1/3, 0, 1/3
       1/3, 0, 1/3, 0, 1/3, 0, 1/3, 0
       0, 1/3, 0, 1/3, 1, 1/3, 1, 1/3
       1/3, 0, 1/3, 0, 1/3, 1, 1/3, 1
       0, 1/3, 0, 1/3, 1, 1/3, 1, 1/3
       1/3, 0, 1/3, 0, 1/3, 1, 1/3, 1];
%% 构造 RGB 三通道的 CFA 可视化表示
C = zeros([size(C_R),3]);
C(:,:,1) = C_R;
C(:,:,2) = C_G;
C(:,:,3) = C_B;
imshow(C, 'InitialMagnification','fit');

% 使用符号变量表示原始 RGB 分量，并构造 CFA 的符号表达式
syms R G B;
CFA = C_R*R+C_G*G+C_B*B;

%% 为每个频率位置生成对应的基函数矩阵
[r,c] = size(C_R);
W = cell(r,c);% 存储每个频率坐标对应的复指数基
for dx = 1:c
    for dy = 1:r
        % y 为列向量，用于构造二维离散傅里叶基
        y = (0:r-1)';
        T = zeros(r,c);
        for x = 1:c
            % 逐列生成当前频率坐标下的二维复指数基函数
            Tvec = exp(-2*pi*1i*((dx-1)/c*(x-1)+(dy-1)/r*y));            
            T(:,x) = Tvec;
        end          
        % 归一化后保存当前频率位置对应的基矩阵
        W{dy,dx} = T/(r*c);        
    end% 遍历第 dy 个频率行
end% 遍历第 dx 个频率列

%% 计算 CFA 在各个频率位置上的符号系数，并分离 RGB 权重
F = [R];
zero_thresh = 1e-6;
F_R = zeros(r,c);
F_G = zeros(r,c);
F_B = zeros(r,c);
for ii = 1:c
    for jj = 1:r
        % 当前频率基与 CFA 相乘后求和，得到该频率位置的响应
        this_F = W{jj,ii}.*CFA;
        F(jj,ii) = sum(this_F(:));

        % 分别提取该频率响应中 R、G、B 三个符号变量的系数
        fR = get_RGB_coef(F(jj,ii),R,[R,G,B]);
        fR = thresh(fR,zero_thresh);
        fG = get_RGB_coef(F(jj,ii),G,[R,G,B]);
        fG = thresh(fG,zero_thresh);
        fB = get_RGB_coef(F(jj,ii),B,[R,G,B]);
        fB = thresh(fB,zero_thresh);        

        % 重新组合为更直观的符号形式，并分别记录三个通道的系数矩阵
        F(jj,ii) = fR*R+fG*G+fB*B;
        F_R(jj,ii) = fR;
        F_G(jj,ii) = fG;
        F_B(jj,ii) = fB;
    end
end


disp(F)


end

function x = thresh(x,epsilon)
% 将实部和虚部中绝对值小于阈值的数值置零，便于结果展示
x = real(x).*(~(abs(real(x))<epsilon))+1i*imag(x).*(~(abs(imag(x))<epsilon));
end

function f = get_RGB_coef(f,var,all_syms)
% 将除目标变量外的其余符号变量置零，并提取目标变量的系数
rest_syms = all_syms(all_syms ~= var);
for ii = 1:length(rest_syms)
    f = subs(f,rest_syms(ii),0);
end
f = double(subs(f,var,1));

end