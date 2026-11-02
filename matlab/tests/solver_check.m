% Solver check: runs wrapper_flow_diffusion_qBOLD (unchanged) on the per-subject ROI medians in data/
% (one 6-voxel image per subject: cortical GM + 5 lobes) and writes the wrapper's SO2 and OEF to
% results/solver_check/wrapper_roi.csv, compared with the Python solver in notebooks/solver_check.ipynb.
% Run from the repo root: matlab -batch "run('matlab/tests/solver_check.m')"
root = pwd;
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
