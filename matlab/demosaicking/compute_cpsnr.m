function cpsnr = compute_cpsnr(I,Igt,bounder)
if ~isequal(size(I),size(Igt))
    error('The image size should be the same!');
end

I = I(bounder+1:end-bounder,bounder+1:end-bounder,:);
Igt = Igt(bounder+1:end-bounder,bounder+1:end-bounder,:);
E = double(I)-double(Igt);
mse = mean(E(:).^2);
if max(Igt(:))>2
    cpsnr = 10*log10(255^2/mse);
else
    cpsnr = 10*log10(1.0/mse);
end

end
