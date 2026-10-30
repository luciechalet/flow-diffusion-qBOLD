% Aug 2026, Lucie Chalet, University of Chieti-Pescara
% Returns the shell prefix that runs python inside the pipeline's micromamba
% environment, so the MATLAB wrappers resolve python the same way the master_*.sh
% files do (micromamba run -n "$MAMBA_ENV_UTILITIES" python).
% Usage:
%       cmd = sprintf('%s "%s" --json_path %s ...', python_cmd(), json_edit, ...);

function prefix = python_cmd()
    % Prefer $MAMBA_EXE over PATH: FSL ships its own micromamba binary which shadows the
    % user's on PATH, and only agrees with it because MAMBA_ROOT_PREFIX happens to be exported.
    mamba_exe = getenv('MAMBA_EXE');
    if isempty(mamba_exe)
        mamba_exe = 'micromamba';
    end

    env_name = getenv('MAMBA_ENV_UTILITIES');
    if isempty(env_name)
        error("python_cmd:NoEnv", ...
            ["MAMBA_ENV_UTILITIES is not set, so the python environment cannot be resolved. " + ...
            "Source master_vars.sh before launching MATLAB, or for a standalone run: " + ...
            "setenv('MAMBA_ENV_UTILITIES', 'neuroimaging')"])
    end

    prefix = sprintf('"%s" run -n "%s" python', mamba_exe, env_name);

end