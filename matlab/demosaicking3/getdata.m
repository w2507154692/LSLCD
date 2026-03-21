function img_org = getdata(datafolder)
nodata = 24;
img_org = cell(nodata,1);
for idata = 1:nodata
    imname = sprintf('%s\\kodim%2.2d.png',datafolder,idata);
    img_org{idata} = imread(imname);
end

end