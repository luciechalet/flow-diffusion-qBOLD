%% lucie chalet, @ITAB2025
% This function applies the flow diffusion X mqBOLD model
% Input data:
% - T2* map in subject space
% - T2 map in subject space
% - CBF map in subject space
% - GM mask in subject space
% - Hb concentration from T1b
% Ouput data:
% - Estimated SO2 in GM
% - Estimated CBV in GM
% - Estimated MTT in GM
% - Estimated OEF in GM
% - Estimated CMRO2 in GM

function wrapper_flow_diffusion_qBOLD(t2starStructFile, t2StructFile, CBFStructFile, PathMask, OutputDir, Hb, PaO2, PaCO2, modelOpts)
% Set default values for PaO2 and PaCO2 if not provided
arguments
    t2starStructFile (1,1) string
    t2StructFile (1,1) string
    CBFStructFile (1,1) string
    PathMask (1,1) string
    OutputDir (1,1) string
    Hb (1,1) double = 15
    PaO2 (1,1) double = 120
    PaCO2 (1,1) double = 37.6
    modelOpts.CrhoK (1,1) double {mustBePositive} = 2.10
end
disp('Parsing arguments for the flow diffusion qBOLD wrapper function.')
disp('Filepaths:')
disp(strcat('T2* struct file: ', t2starStructFile))
disp(strcat('T2 struct file: ', t2StructFile))
disp(strcat('CBF struct file: ', CBFStructFile))
disp(strcat('Mask file: ', PathMask))
disp(strcat('Output directory: ', OutputDir))
disp('Physiological parameters:')
disp(strcat('Hb: ', num2str(Hb), ' mLO2/dL'))
disp(strcat('PaO2: ', num2str(PaO2), ' mmHg'))
disp(strcat('PaCO2: ', num2str(PaCO2), ' mmHg'))
disp(strcat('C*rho/k: ', num2str(modelOpts.CrhoK)))

orig_dir = pwd;
script_dir = fileparts(mfilename('fullpath'));
json_edit = fullfile(script_dir, '..', 'python_functions', 'json_edit.py');

%% Initialize
if exist(OutputDir, 'dir') ~= 7
    mkdir(OutputDir);
end

[~,T2sFileName,~]=fileparts(t2starStructFile);
T2sFileNameParts=split(T2sFileName,"_desc-");
prefix_T2s=strcat(T2sFileNameParts(1),"_desc-");
suffix_T2s=split(T2sFileNameParts(2),"_");
method_T2s=suffix_T2s(1);

[~,CBFFileName,~]=fileparts(CBFStructFile);
CBFFileNameParts=split(CBFFileName,"_desc-");
prefix_CBF=strcat(CBFFileNameParts(1),"_desc-");

[~,T2FileName,~]=fileparts(t2StructFile);
T2FileNameParts=split(T2FileName,"_desc-");
suffix_T2=split(T2FileNameParts(2),"_");
method_T2=suffix_T2(1);

% Compare the prefixes and take the longest one
if strcmp(prefix_T2s, prefix_CBF)
    % If they are the same, take either one
    prefix = prefix_T2s;
else
    % If they are different, take the longest one
    if length(prefix_T2s) > length(prefix_CBF)
        prefix = prefix_T2s;
    else
        prefix = prefix_CBF;
    end
end

% Display the chosen prefix
disp(['Output files prefix: ', prefix]);
disp(['T2* method: ', method_T2s]);
disp(['T2 method: ', method_T2]);


info=niftiinfo(CBFStructFile);

%% Define constants
fixedP.B0 = 3; % T - static magnetic field strength
fixedP.gamma = 2.675e8; % rad⋅s−1⋅T−1 - gyromagnetic ratio
fixedP.Gblood = ((1/3).*fixedP.gamma.*fixedP.B0)/1e6; % Hz/ppm SI - Geometry of field deformation induced by straight cylinders (model for blood vessels)
fixedP.O2conv=44.66; % 1 mLO2/mL ≈ 44.66µmolO2/mL conversion of mL O2 to µmolO2
fixedP.h=2.8; % Hill coefficient, adimensional
fixedP.k=3; % oxygen effective permeability (3 µmol/mmHg/mL/min)
fixedP.rho=2; % relation between CBVv and CBVcap (2)
fixedP.phi=1.32; % Oxygen binding capacity of hemoglobin, ml of oxygen/g of Hb
fixedP.eps=0.0031;%mL/mmHg/dL the oxygen plasma solubility
fixedP.w = 1e4; % tested weights for the constraint of sum of compartment susceptibilities in the inverse model = QSM
fixedP.DeltaXi_RBCo_Water = (-4*pi*0.014); % ppm SI - Susceptibility difference between fully oxygenated RBC and water in SI Berg et al., 2021
fixedP.DeltaXi0 = (4*pi*0.264); % ppm SI - Susceptibility difference between fully oxygenated and fully deoxygenated RBC in SI
% Tissue compartment contributions:
% R2s_t=3.74*fixedP.B0+9.77;
% R2_t=1.75*fixedP.B0+7.77;
% fixedP.R2p_t=R2s_t-R2_t;
fixedP.R2p_t=0;
fixedP.Crho_k=modelOpts.CrhoK; % s⁻¹ g⁻β dLβ / (µmol/mmHg/ml/min) default 2.10 (data driven voxel wise); 8.8 Arho/k in AMC paper
fixedP.C=fixedP.Crho_k*fixedP.k/fixedP.rho; % s⁻¹ extract rho and k from the C*rho/k factor for CBV and MTTcap calculations

%% fixed input parameters in model
initP.Yv = 0.65;
initP.Hb=Hb;% Hemoglobin mLO2/dL
initP.Hct_v=initP.Hb*3/100;
initP.Hct=initP.Hct_v*0.85;% Hematocrit

initP.PmO2=0;% PmO2 oxygen pressure at the mitochondria mmHg (0 in the healthy brain)
initP.PaO2=PaO2;           % mmHg
HCO3m=24; %mmol/L;
pH=6.1+log10(HCO3m/(0.03*PaCO2)); % (Henderson–Hasselbalch)
initP.P50=221.87-26.37*pH; % blood oxygen tension at which haemoglobin is 50% saturated (mmHg)

%% Output names
suffix="flow-diffusion-qBOLD";


%% load files
if ~isfile(PathMask)
    disp(strcat("Missing mask file: ",PathMask));
    exit;
end
mask=niftiread(PathMask);
mask=logical(mask>0.5);

if ~isfile(CBFStructFile)
    disp(strcat("Missing file of CBF map in structural space: ",CBFStructFile));
    exit;
end
CBF=niftiread(CBFStructFile);

if ~isfile(t2starStructFile)
    disp(strcat("Missing file of T2s map in structural space: ",t2starStructFile));
    exit;
end
T2s=niftiread(t2starStructFile);

if ~isfile(t2StructFile)
    disp(strcat("Missing file of T2 map in structural space: ",t2StructFile));
    exit;
end
T2=niftiread(t2StructFile);

%% Preliminary data curation
CBF(CBF<=10)=NaN;CBF(CBF>100)=NaN;
T2(T2<50)=NaN;T2(T2>500)=NaN;
T2s(T2s<5)=NaN;T2s(T2s>200)=NaN;

%% Convert data
r2=mask./(T2/1000);r2(r2<0.01)=NaN; % ms to Hz
r2s=mask./(T2s/1000);r2s(r2s>100)=NaN; % ms to Hz

%% Format data
CBF_flat=CBF(mask==1);
r2_flat=r2(mask==1);
r2s_flat=r2s(mask==1);
disp("Mean relaxation rate (R2p): "+num2str(nanmean(r2s_flat-r2_flat))+" Hz")

%% Define output
flat_eSO2=zeros(size(r2s_flat));
flat_eCBV=zeros(size(r2s_flat));
flat_eMTT=zeros(size(r2s_flat));
flat_MTTcap=zeros(size(r2s_flat));
flat_eOEF=zeros(size(r2s_flat));
flat_eCMRO2=zeros(size(r2s_flat));

minima=0;
%% Starting the parallel computing loop on mqBOLD flowDiffusion solver
disp('Fitting process starts')
tic
parfor pix=1:size(r2s_flat,1)
    % r2_flat(pix) = r2_flat(pix) -2;
    if isnan(CBF_flat(pix)) || isnan(r2s_flat(pix)) || isnan(r2_flat(pix)) || (r2s_flat(pix) - r2_flat(pix) - fixedP.R2p_t) < 0
        flat_eSO2(pix)=NaN;flat_eCBV(pix)=NaN;flat_eMTT(pix)=NaN;flat_eOEF(pix)=NaN;flat_eCMRO2(pix)=NaN;flat_eMTT(pix)=NaN;
        continue;
    end
    [eSO2i,eCBVi,eMTTi,eOEFi,eCMRO2i,MTTcapi] = flow_diffusion_qBOLD_solver(double(r2s_flat(pix)),double(CBF_flat(pix)), initP, fixedP,'R2',double(r2_flat(pix)));
    flat_eSO2(pix) = eSO2i;
    flat_eCBV(pix) = eCBVi;
    flat_eMTT(pix) = eMTTi;
    flat_MTTcap(pix) = MTTcapi;
    flat_eOEF(pix) = eOEFi;
    flat_eCMRO2(pix) = eCMRO2i;
    if eSO2i>=0.947
        minima=minima+1;
    end
end
disp('Done')
toc
disp(strcat(num2str(sum(~isnan(flat_eSO2))*100/size(r2s_flat,1)),'% of the voxels analyzed and minima encountered in ',num2str(minima*100/sum(~isnan(flat_eSO2)),'% of these analyzed voxels')))

%% format output data
eSO2=zeros(size(mask));eSO2(mask==1)=real(flat_eSO2);
eCBV=zeros(size(mask));eCBV(mask==1)=real(flat_eCBV);
eMTT=zeros(size(mask));eMTT(mask==1)=real(flat_eMTT);
MTTcap=zeros(size(mask));MTTcap(mask==1)=real(flat_MTTcap);
eOEF=zeros(size(mask));eOEF(mask==1)=real(flat_eOEF);
eCMRO2=zeros(size(mask));eCMRO2(mask==1)=real(flat_eCMRO2);

%% Save fit data and parameters
save(fullfile(OutputDir,strcat(prefix,suffix,'.mat')),"initP","fixedP","eSO2","eCBV","eMTT","eOEF","eCMRO2");

%% Save maps to nifti file
info2 = info;
info2.Filemoddate = char(datetime('now'));

% eSO2
info2.Filename = strcat(prefix,suffix,'_SO2');
info2.Datatype = class(eSO2);
niftiwrite(eSO2, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "fraction"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for SO2 (status %d): %s", status, out)
end

% eCBV
info2.Filename = strcat(prefix,suffix,'_CBV');
info2.Datatype = class(eCBV);
niftiwrite(eCBV, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "fraction"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for CBV (status %d): %s", status, out)
end

% eMTT
info2.Filename = strcat(prefix,suffix,'_MTT');
info2.Datatype = class(eMTT);
niftiwrite(eMTT, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "s"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for MTT (status %d): %s", status, out)
end

% eMTTcap
info2.Filename = strcat(prefix,suffix,'_MTTcap');
info2.Datatype = class(MTTcap);
niftiwrite(MTTcap, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "s"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for MTTcap (status %d): %s", status, out)
end

% eOEF
info2.Filename = strcat(prefix,suffix,'_OEF');
info2.Datatype = class(eOEF);
niftiwrite(eOEF, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "fraction"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for OEF (status %d): %s", status, out)
end

% eCMRO2
info2.Filename = strcat(prefix,suffix,'_CMRO2');
info2.Datatype = class(eCMRO2);
niftiwrite(eCMRO2, fullfile(OutputDir,info2.Filename), info2, Compressed=true);
cmd = sprintf('%s "%s" --json_path %s --description "Flow-diffusion qBOLD [T2=%s, T2s=%s, Hb=%s, PaO2=%s, PaCO2=%s, CpK=%s]" --output_file %s --calling_script %s --set-field "Units" "µmolO2/100g/min"', ...
        python_cmd(), json_edit, replace(t2starStructFile, '.nii.gz', '.json'), ...
        method_T2, method_T2s, num2str(Hb), num2str(PaO2), num2str(PaCO2), num2str(fixedP.Crho_k), ...
        fullfile(OutputDir,strcat(info2.Filename,'.json')), ...
        mfilename('fullpath'));
[status, out] = system(cmd);
if status ~= 0
    warning("wrapper_flow_diffusion_qBOLD:SidecarFailed", "json_edit.py failed for CMRO2 (status %d): %s", status, out)
end


disp(strcat("Output maps saved in: ", OutputDir))
clear eCMRO2 eOEF eMTT MTTcap eCBV eSO2 flat_eCMRO2 flat_eOEF flat_eMTT flat_MTTcap flat_eSO2 flat_eCBV r2s_flat r2_flat r2s r2 CBF CBF_flat
end

function [eYv,eCBV,eMTT,eOEF,eCMRO2,MTTcap] = flow_diffusion_qBOLD_solver(R2s,cbf,initP,fixedP, varargin)

%% parsing
for ii = 1:2:length(varargin)
    if strcmp('R2', varargin{ii})
        initP.R2=varargin{ii+1};
    end
end

initP.CaO2 = calc_CaO2(initP.PaO2,initP.P50,initP.Hb,fixedP);

fR2Pintra = @(x) funcR2Pintra(cbf,x,initP.Hb,initP.Hct,initP.CaO2,initP.P50,initP.PmO2,fixedP);
solveMe = @(x) R2s - initP.R2 - fR2Pintra(x) - fixedP.R2p_t;

% Solve the system
y0 = initP.Yv;
options = optimoptions('fsolve', 'Display', 'none');
[y,fval] = fsolve(solveMe, y0, options);

eYv = round(y,3);

eCBV = funcCBV(cbf,eYv,initP.Hb,initP.CaO2,initP.P50,initP.PmO2,fixedP);
eOEF = funcOEF(eYv,initP.Hb,initP.CaO2,fixedP);
eMTT=(eCBV.*100./cbf).*60;
eCMRO2=cbf.*eOEF.*initP.CaO2.*0.01.*fixedP.O2conv; % µmolO2/100g/min
%MTTcap=funcMTTcap(eYv,initP.Hb,initP.CaO2,initP.P50,initP.PmO2,fixedP); 
MTTcap=funcMTTcap(cbf,eCBV,fixedP);
end

%% Physiological models
function SaO2=calc_SaO2(PaO2,P50,h)
%SaO2=1./((23400./(PaO2.^3+150*PaO2))+1);
SaO2=1/(1+(P50/PaO2)^h);
end

function CaO2=calc_CaO2(PaO2,P50,Hb,fixedP)
SaO2=calc_SaO2(PaO2,P50,fixedP.h);
CaO2=fixedP.phi.*Hb.*SaO2+PaO2.*fixedP.eps; % mL/dL
end

function oef=funcOEF(y,hb,cao2,fixedP)
oef= 1-(y.*fixedP.phi.*hb)./cao2;
end

function cbv=funcCBV(cbf,y,hb,cao2,p50,pmo2,fixedP)
oef=funcOEF(y,hb,cao2,fixedP);
% cbv=r.*(cbf.*0.01.*oef.*cao2.*0.01.*fixedP.O2conv)./(fixedP.k.*(p50.*(2./oef-1).^(1/fixedP.h)-pmo2));
cbv=fixedP.rho.*(cbf.*0.01.*oef.*cao2.*0.01.*fixedP.O2conv)./(fixedP.k.*(p50.*(2./oef-1).^(1/fixedP.h)-pmo2)); % rho and k are now combined in the A*rho/k factor based on the paper of AMC
end 

function xintra=funcXintra(y,hct,fixedP)
%xintra=funcCBV(cbf,y,hb,cao2,r,p50,pmo2,fixedP).*(fixedP.DeltaXi0.*(1-y)+fixedP.DeltaXi_RBCo_Water).*hct; % x = [CBV,Y,Hct] Intravascular magnetic susceptibility [ppm SI]
xintra=(fixedP.DeltaXi0.*(1-y)+fixedP.DeltaXi_RBCo_Water).*hct; % CBV was removed to keep units consistant with integration of Arho/k
end

function r2pintra=funcR2Pintra(cbf,y,hb,hct,cao2,p50,pmo2,fixedP)
xintra=funcXintra(y,hct,fixedP);
r2pintra=funcCBV(cbf,y,hb,cao2,p50,pmo2,fixedP).*fixedP.C.*(fixedP.Gblood*1e6).*abs(xintra*1e-6); % x = [Xintra] Intravascular contribution to signal decay R2' [Hz]
end

% function MTTcap=funcMTTcap(y,hb,cao2,p50,pmo2,fixedP)
% oef=funcOEF(y,hb,cao2,fixedP);
% MTTcap=(oef.*cao2.*fixedP.O2conv)./(fixedP.k.*(p50.*((2/oef)-1)^(1/fixedP.h)-pmo2));
% end

function MTTcap=funcMTTcap(cbf,cbv,fixedP)
MTTcap=60*(cbv/(cbf*0.01*fixedP.rho));
end