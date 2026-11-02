% Solver check: runs wrapper_flow_diffusion_qBOLD (unchanged) on the per-subject ROI medians in data/
% (one 6-voxel image per subject: cortical GM + 5 lobes) and writes the wrapper's SO2 and OEF to
% results/solver_check/wrapper_roi.csv, compared with the Python solver in notebooks/solver_check.ipynb.
% Run from the repo root: matlab -batch "run('matlab/tests/solver_check.m')"
root = fullfile(fileparts(mfilename('fullpath')), '..', '..'); % repo root, two levels above matlab/tests/
addpath(fullfile(root, 'matlab', 'wrappers'));
work = fullfile(root, 'results', 'solver_check', 'wrapper_run'); 
if ~exist(work, 'dir'); mkdir(work); end
CRHO_K = 2.01; % = sim_utils.CRHO_K

roi = readtable(fullfile(root, 'data', 'roi_medians_calibration.csv'), 'TextType', 'string');
roi = roi(roi.method == "qBOLD", :);
phys = readtable(fullfile(root, 'data', 'subject_physiology.csv'), 'TextType', 'string');
snr = readtable(fullfile(root, 'data', 'snr_summary.csv'), 'TextType', 'string');
ROIS = ["cortical GM", "Frontal", "Temporal", "Insula", "Parietal", "Occipital"];
out = table();

for i = 1:height(phys)
    s = phys.subject(i);
    r2p = zeros(numel(ROIS), 1); cbf = zeros(numel(ROIS), 1);
    for j = 1:numel(ROIS)
        sel = roi.subject == s & roi.ROI == ROIS(j);
        r2p(j) = roi.median(sel & roi.map == "R2'");
        cbf(j) = roi.median(sel & roi.map == "CBF");
    end
    T2 = repmat(snr.T2_brain_median(snr.subject == s), numel(ROIS), 1); % ms, the subject's brain median
    T2s = 1000 ./ (r2p + 1000 ./ T2); % ms, chosen so that the wrapper's R2' = 1000/T2* - 1000/T2 equals the ROI median
    base = fullfile(work, s + "_desc-check_");
    niftiwrite(T2s, base + "T2starmap", Compressed=true);
    niftiwrite(T2, base + "T2map", Compressed=true);
    niftiwrite(cbf, base + "CBF", Compressed=true);
    niftiwrite(ones(numel(ROIS), 1), base + "mask", Compressed=true);
    writelines("{}", base + "T2starmap.json"); % empty sidecar: the wrapper builds each output sidecar from the T2* one
    wrapper_flow_diffusion_qBOLD(base + "T2starmap.nii.gz", base + "T2map.nii.gz", base + "CBF.nii.gz", base + "mask.nii.gz", work, ...
        phys.Hb(i), phys.PaO2(i), phys.PaCO2(i), CrhoK=CRHO_K);
    r = load(fullfile(work, s + "_desc-flow-diffusion-qBOLD.mat"), "eSO2", "eOEF");
    out = [out; table(repmat(s, numel(ROIS), 1), ROIS', r2p, cbf, T2, T2s, r.eSO2(:), r.eOEF(:), ...
        'VariableNames', ["subject", "ROI", "R2p", "CBF", "T2", "T2s", "SO2_matlab", "OEF_matlab"])]; %#ok<AGROW>
end
writetable(out, fullfile(root, 'results', 'solver_check', 'wrapper_roi.csv'));
disp("Wrote " + height(out) + " rows to results/solver_check/wrapper_roi.csv")
