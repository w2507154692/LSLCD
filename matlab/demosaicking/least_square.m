function [hC1,hC2] = least_square(train_img,cfa,Nfilt)
if ~exist('Nfilt','var')
    Nfilt = 21; %horizontal and vertical support of least-squares filter (odd)
end
%% parameters
MS = 96; %subimage blocksize
MS2 = MS*MS; % number of samples per subblock
frame = 11; %frame size to avoid edge effects
Nfiltp = (Nfilt-1)/2;
NT = Nfilt*Nfilt; % total number of filter coefficients
%% training data
pcfa = cfa.pcfa;
M = cfa.M;
C1_loc = cfa.C1_loc; % C1 location in [0,1)
C2_loc = cfa.C2_loc; % C2 location in [0,1)
[m,n,~] = size(train_img{1});
NBLK1 = fix((m-2*frame)/MS);
NBLK2 = fix((n-2*frame)/MS);
[m_c1,m_c2] = modulate(m,n,C1_loc,C2_loc);% 调试函数
noRedudant1 = length(m_c1);
noRedudant2 = length(m_c2);
%% loop train images
%Initialize matrices and vectors for accumulation
ATfC1m = cell(noRedudant1,1);
for ii = 1:noRedudant1
    ATfC1m{ii} = zeros(NT,1);
end%ii
ATfC2m = cell(noRedudant2,1);
for ii = 1:noRedudant2
    ATfC2m{ii} = zeros(NT,1);
end%ii
ATA = zeros(NT,NT);
for iImg = 1:length(train_img)
    %% Create CFA image
    img = train_img{iImg};
    img = double(img);
    img_mosaicked = mosaick(img,pcfa);
    %% multiplex
    [L,C1,C2] = multiplex(img,M);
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
        C1m{ii} = (C1m{ii}.*m_c1{ii})*cfa.C1_coeff(ii);  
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
        C2m{ii} = (C2m{ii}.*m_c2{ii})*cfa.C2_coeff(ii);  
    end%ii  
    %% check !!!
    is_check = false;
    if is_check
        L_non = C1m{1};
        for ii = 2:length(C1m)
            L_non = L_non+C1m{ii};
        end
        for ii = 1:length(C2m)
            L_non = L_non+C2m{ii};
        end
        err = img_mosaicked-L_non-L;
        norm(err,'fro')
    end
    %% Loop over subblocks of the image
    for b1 = 1:NBLK1
        for b2 = 1:NBLK2            
            fC1m = cell(noRedudant1,1);
            for ii = 1:noRedudant1
                fC1m{ii} = reshape(C1m{ii}(frame+(b1-1)*MS:frame+b1*MS-1,...
                    frame+(b2-1)*MS:frame+b2*MS-1),MS2,1);
            end%ii
            fC2m = cell(noRedudant2,1);
            for ii = 1:noRedudant2
                fC2m{ii} = reshape(C2m{ii}(frame+(b1-1)*MS:frame+b1*MS-1,...
                    frame+(b2-1)*MS:frame+b2*MS-1),MS2,1);
            end%ii
            %compute the A matrix column by column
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
            ATA = ATA + A'*A;
        end%NBLK2
    end%NBLK1
end%iImg
%% compute filter
hC1_1D = cell(noRedudant1,1);
for ii = 1:noRedudant1
    hC1_1D{ii} = ATA\ATfC1m{ii};
end%ii
hC2_1D = cell(noRedudant2,1);
for ii = 1:noRedudant2
    hC2_1D{ii} = ATA\ATfC2m{ii};
end%ii

hC1 = cell(noRedudant1,1);
for ii = 1:noRedudant1
    hC1{ii} = reshape(hC1_1D{ii},Nfilt,Nfilt)';
end%ii
hC2 = cell(noRedudant2,1);
for ii = 1:noRedudant2
    hC2{ii} = reshape(hC2_1D{ii},Nfilt,Nfilt)';
end%ii


end%function
