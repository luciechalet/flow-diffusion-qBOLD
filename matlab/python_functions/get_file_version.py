# This function retrieves the version of a specified file in a git repository. 
# It uses the subprocess module to execute git commands and extract the version information.

import subprocess
import argparse
import os
 
def get_file_commit(filepath):
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%h", "--", filepath],
            capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.abspath(filepath))
        )
        commit_hash = result.stdout.strip()
        if commit_hash:
            return commit_hash
        return "unknown"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get the git commit hash for a specified file.")
    parser.add_argument("filepath", help="Path to the file to check.")
    args = parser.parse_args()
    
    try:
        commit_hash = get_file_commit(args.filepath)
        print(f"Latest commit hash for {args.filepath}: {commit_hash}")
    except subprocess.CalledProcessError as e:
        print(f"Error retrieving commit hash: {e}")