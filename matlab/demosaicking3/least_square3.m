function [hC1,hC2,hC3] = least_square3(train_img,cfa,Nfilt)
if ~exist('Nfilt','var')
    Nfilt = 21; % 最小二乘滤波器在水平和垂直方向上的支撑大小，取奇数
end
%% 参数设置
MS = 96; % 子图块大小
MS2 = MS*MS; % 每个子图块中包含的样本数
frame = 11; % 为避免边界效应而预留的边框宽度
Nfiltp = (Nfilt-1)/2;
NT = Nfilt*Nfilt; % 滤波器系数总数

%% 训练数据与 CFA 参数
pcfa = cfa.pcfa;
M = cfa.M;
C1_loc = cfa.C1_loc; % C1 分量在归一化频域中的位置，范围为 [0,1)
C2_loc = cfa.C2_loc; % C2 分量在归一化频域中的位置，范围为 [0,1)
C3_loc = cfa.C3_loc; % C3 分量在归一化频域中的位置，范围为 [0,1)
[m,n,~] = size(train_img{1});
NBLK1 = fix((m-2*frame)/MS);
NBLK2 = fix((n-2*frame)/MS);
[m_c1,m_c2,m_c3] = modulate3(m,n,C1_loc,C2_loc,C3_loc);% 生成三个色度分量对应的调制模板
noRedudant1 = length(m_c1);
noRedudant2 = length(m_c2);
noRedudant3 = length(m_c3);

%% 遍历训练图像并累计最小二乘方程所需量
% 初始化累加矩阵与向量，用于后续汇总全部训练样本的信息
ATfC1m = cell(noRedudant1,1);
for ii = 1:noRedudant1
    ATfC1m{ii} = zeros(NT,1);
end%ii
ATfC2m = cell(noRedudant2,1);
for ii = 1:noRedudant2
    ATfC2m{ii} = zeros(NT,1);
end%ii
ATfC3m = cell(noRedudant3,1);
for ii = 1:noRedudant3
    ATfC3m{ii} = zeros(NT,1);
end%ii
ATA = zeros(NT,NT);
for iImg = 1:length(train_img)
    %% 生成当前训练图像对应的马赛克图像
    img = train_img{iImg};
    img = double(img);
    img_mosaicked = mosaick(img,pcfa);

    %% 将图像分解为亮度项和三个色度项
    [L,C1,C2,C3] = multiplex3(img,M);

    % 处理 C1 分量
    C1m = cell(noRedudant1,1);
    % 根据 CFA 配置决定当前冗余项是否需要取共轭
    for ii = 1:noRedudant1
        if cfa.C1_isconj(ii)
             C1m{ii} = conj(C1);
        else
            C1m{ii} = C1;
        end        
    end%ii    
    % 对 C1 分量施加对应的空间调制，并乘上其权重系数
    for ii = 1:noRedudant1
        C1m{ii} = (C1m{ii}.*m_c1{ii})*cfa.C1_coeff(ii);  
    end%ii
    
    % 处理 C2 分量
    C2m = cell(noRedudant2,1);
    % 根据 CFA 配置决定当前冗余项是否需要取共轭
    for ii = 1:noRedudant2
        if cfa.C2_isconj(ii)
             C2m{ii} = conj(C2);
        else
            C2m{ii} = C2;
        end        
    end%ii    
    % 对 C2 分量施加对应的空间调制，并乘上其权重系数
    for ii = 1:noRedudant2
        C2m{ii} = (C2m{ii}.*m_c2{ii})*cfa.C2_coeff(ii);  
    end%ii 
    
    % 处理 C3 分量
    C3m = cell(noRedudant3,1);
    % 根据 CFA 配置决定当前冗余项是否需要取共轭
    for ii = 1:noRedudant3
        if cfa.C3_isconj(ii)
             C3m{ii} = conj(C3);
        else
            C3m{ii} = C3;
        end        
    end%ii    
    % 对 C3 分量施加对应的空间调制，并乘上其权重系数
    for ii = 1:noRedudant3
        C3m{ii} = (C3m{ii}.*m_c3{ii})*cfa.C3_coeff(ii);  
    end%ii

    %% 可选一致性检查：验证各分量重构后是否与马赛克图像匹配
    is_check = false;
    if is_check
        L_non = C1m{1};
        for ii = 2:length(C1m)
            L_non = L_non+C1m{ii};
        end
        for ii = 1:length(C2m)
            L_non = L_non+C2m{ii};
        end
        for ii = 1:length(C3m)
            L_non = L_non+C3m{ii};
        end
        err = img_mosaicked-L_non-L;
        norm(err,'fro')
    end

    %% 遍历图像中的所有子块，累计正规方程中的各项
    for b1 = 1:NBLK1
        for b2 = 1:NBLK2            
            fC1m = cell(noRedudant1,1);
            for ii = 1:noRedudant1
                % 提取当前子块内对应的 C1 调制分量，并拉直为列向量
                fC1m{ii} = reshape(C1m{ii}(frame+(b1-1)*MS:frame+b1*MS-1,...
                    frame+(b2-1)*MS:frame+b2*MS-1),MS2,1);
            end%ii
            fC2m = cell(noRedudant2,1);
            for ii = 1:noRedudant2
                % 提取当前子块内对应的 C2 调制分量，并拉直为列向量
                fC2m{ii} = reshape(C2m{ii}(frame+(b1-1)*MS:frame+b1*MS-1,...
                    frame+(b2-1)*MS:frame+b2*MS-1),MS2,1);
            end%ii
            fC3m = cell(noRedudant3,1);
            for ii = 1:noRedudant3
                % 提取当前子块内对应的 C3 调制分量，并拉直为列向量
                fC3m{ii} = reshape(C3m{ii}(frame+(b1-1)*MS:frame+b1*MS-1,...
                    frame+(b2-1)*MS:frame+b2*MS-1),MS2,1);
            end%ii

            % 逐列构造最小二乘问题中的观测矩阵 A
            A = zeros(MS2,NT);
            for c1 = 1:Nfilt
                for c2 = 1:Nfilt
                    col = 1 + (c1-1)*Nfilt +(c2-1);
                    A(:,col) = reshape(img_mosaicked...
                        (frame+(b1-1)*MS-(c1-1-Nfiltp):frame+b1*MS-1-(c1-1-Nfiltp),...
                        frame+(b2-1)*MS-(c2-1-Nfiltp):frame+b2*MS-1-(c2-1-Nfiltp)),MS2,1);
                end
            end            
            for ii = 1:noRedudant1
                ATfC1m{ii} = ATfC1m{ii} + A'*fC1m{ii};
            end%ii
            for ii = 1:noRedudant2
                ATfC2m{ii} = ATfC2m{ii} + A'*fC2m{ii};
            end%ii
            for ii = 1:noRedudant3
                ATfC3m{ii} = ATfC3m{ii} + A'*fC3m{ii};
            end%ii
            ATA = ATA + A'*A;
        end%NBLK2
    end%NBLK1
end%iImg

%% 求解最小二乘滤波器系数
hC1_1D = cell(noRedudant1,1);
for ii = 1:noRedudant1
    hC1_1D{ii} = ATA\ATfC1m{ii};
end%ii
hC2_1D = cell(noRedudant2,1);
for ii = 1:noRedudant2
    hC2_1D{ii} = ATA\ATfC2m{ii};
end%ii
hC3_1D = cell(noRedudant3,1);
for ii = 1:noRedudant3
    hC3_1D{ii} = ATA\ATfC3m{ii};
end%ii

% 将一维滤波器系数向量恢复为二维滤波器模板
hC1 = cell(noRedudant1,1);
for ii = 1:noRedudant1
    hC1{ii} = reshape(hC1_1D{ii},Nfilt,Nfilt)';
end%ii
hC2 = cell(noRedudant2,1);
for ii = 1:noRedudant2
    hC2{ii} = reshape(hC2_1D{ii},Nfilt,Nfilt)';
end%ii
hC3 = cell(noRedudant3,1);
for ii = 1:noRedudant3
    hC3{ii} = reshape(hC3_1D{ii},Nfilt,Nfilt)';
end%ii


end%function
