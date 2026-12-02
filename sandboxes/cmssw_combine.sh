#!/usr/bin/env bash

# Script that sets up a CMSSW environment with combine and CombineHarvester in $CF_CMSSW_BASE.
# Pure CMSSW environment (no columnflow venv on top), used by cf.cms.CombineFits to run the combine commands as
# subprocesses. Versions follow the combine v11.1.0 install docs and the CombineHarvester v4.0.0 README.
# For more info on functionality and parameters, see the generic setup script _setup_cmssw.sh.

action() {
    local shell_is_zsh="$( [ -z "${ZSH_VERSION}" ] && echo "false" || echo "true" )"
    local this_file="$( ${shell_is_zsh} && echo "${(%):-%x}" || echo "${BASH_SOURCE[0]}" )"
    local this_dir="$( cd "$( dirname "${this_file}" )" && pwd )"

    # set variables and source the generic CMSSW setup
    export CF_SANDBOX_FILE="${CF_SANDBOX_FILE:-${this_file}}"
    export CF_SCRAM_ARCH="el9_amd64_gcc13"
    export CF_CMSSW_VERSION="CMSSW_16_0_0"
    export CF_CMSSW_ENV_NAME="$( basename "${this_file%.sh}" )"
    export CF_CMSSW_FLAG="1"  # increment when content changed

    # define custom install function
    cf_cmssw_custom_install() {
        # combine
        git -c advice.detachedHead=false clone --depth 1 --branch v11.1.0 \
            https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit.git HiggsAnalysis/CombinedLimit &&
        # CombineHarvester
        git -c advice.detachedHead=false clone --depth 1 --branch v4.0.0 \
            https://github.com/cms-analysis/CombineHarvester.git CombineHarvester &&
        # always make a clean build (at most 16 cores, shared machines)
        scramv1 b clean &&
        scramv1 b -j "$( n="$( nproc --ignore=2 )"; echo "$(( n < 16 ? n : 16 ))" )"
    }

    # define custom setup function: keep a pure CMSSW python environment, i.e. remove the site-packages of the venvs and
    # conda of the invoking shell / task (same python version as CMSSW, so their site-packages would shadow the CMSSW numpy etc.)
    cf_cmssw_custom_setup() {
        # PYTHONPATH: drop all site-packages outside of /cvmfs and the CMSSW area
        export PYTHONPATH="$( echo "${PYTHONPATH}" | tr ":" "\n" | awk -v base="${CMSSW_BASE}" \
            '!/site-packages\/?$/ || index($0, "/cvmfs/") == 1 || index($0, base) == 1' | paste -sd ":" )"
        # (PATH is kept: the CMSSW bin directories come first, so python3 and the combine tools are taken from CMSSW,
        # and law needs the 'python' of the invoking venv to dump the sandbox environment)
        # (_setup_cmssw.sh prepends CF_INITIAL_PYTHONPATH and CF_PERSISTENT_PYTHONPATH again after this function, so
        # site-packages in those would pass; both hold no site-packages in the default setup)
        unset CF_VENV_PYTHONPATH
        return "0"
    }

    source "${this_dir}/_setup_cmssw.sh" "$@"
}
action "$@"
