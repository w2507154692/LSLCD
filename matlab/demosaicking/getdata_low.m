function img_org = getdata_low(datafolder)
nodata = 10;
img_org = cell(nodata,1);
for idata = 1:nodata
    imname = sprintf('%s\\low%2.2d.png',datafolder,idata);
    img_org{idata} = imread(imname);
end

end