% Aug 2026, Lucie Chalet, University of Chieti-Pescara
% Returns the shell prefix that runs python: the pipeline's micromamba environment if $MAMBA_ENV_UTILITIES is set, otherwise $PYTHON, falling back to python3 (python on Windows).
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
        % Standalone use outside the pipeline: json_edit.py only needs the Python
        % standard library, so any python 3 works. Set $PYTHON to choose one.
        py = getenv('PYTHON');
        if isempty(py)
            if ispc
                py = 'python';
            else
                py = 'python3';
            end
        end
        prefix = sprintf('"%s"', py);
        return
    end

    prefix = sprintf('"%s" run -n "%s" python', mamba_exe, env_name);

end