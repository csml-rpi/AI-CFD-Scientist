"""Keep this user's credentials out of what a model wrote.

Model-written code runs as this user: a case's Allrun and Allrun.post, a
candidate's compiled turbulence model inside the solver, scripts in the
sandboxes. With the NERSC Superfacility key it could reach Perlmutter around
the hpc_* tools and their limits (cfd_langgraph.hpc.perlmutter), and with an
ssh or cloud key, anything else. Each credential folder is covered by an empty
one in the command's own mount namespace; nothing else about the run changes
(same filesystem, devices, processes and network).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Sequence

CREDENTIAL_DIR_NAMES = (".superfacility", ".superfacility_old", ".ssh", ".aws")


def credential_dirs() -> List[Path]:
    return [(Path.home() / name).resolve() for name in CREDENTIAL_DIR_NAMES if (Path.home() / name).is_dir()]


def masks() -> List[str]:
    """bwrap arguments covering each credential folder with an empty tmpfs."""
    return [arg for d in credential_dirs() for arg in ("--tmpfs", str(d))]


def hide_credentials(cmd: Sequence[str]) -> List[str]:
    """``cmd`` run with the credential folders hidden, or unchanged when there
    are none or bubblewrap is missing."""
    hidden = masks()
    bwrap = shutil.which("bwrap")
    if not hidden or not bwrap:
        return list(cmd)
    return [bwrap, "--dev-bind", "/", "/", *hidden, "--", *cmd]
