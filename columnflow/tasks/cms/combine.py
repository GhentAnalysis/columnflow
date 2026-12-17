# coding: utf-8

"""
Task that runs CMS combine on the datacards of :py:class:`~columnflow.tasks.cms.inference.CreateDatacards`
(:py:class:`CombineFits`), and a task plotting its pre- and postfit shapes (:py:class:`PlotPostFit`).

The task itself runs in the columnflow environment. Every combine command is executed as a subprocess in a separate,
pure CMSSW sandbox (default ``$CF_BASE/sandboxes/cmssw_combine.sh``, combine + CombineHarvester), so the python
environments of columnflow and combine never mix.

What is run is defined by a *combine config*, a plain dictionary stored in the analysis auxiliary data
``analysis_inst.x.combine_configs[<name>]`` with the keys

- ``text2workspace`` (list of str): physics model arguments for ``text2workspace.py`` (e.g. ``-P ...``, ``--PO ...``),
  each list entry is one argument (quoted by the task),
- ``pois`` (list of str): the parameters of interest,
- ``freeze`` (list of str, optional): parameters fixed at 1 in the fits (e.g. POIs of the physics model that are not
  measured),
- ``ranges`` (dict, optional): parameter -> ``(min, max)``, e.g. for rateParams written without a range (unbounded in
  combine: no robust-fit crossings, ``plotImpacts.py`` fails on infinite errors),
- ``steps`` (list of ``(name, command)`` or ``(name, command, options)``): commands run in order after the fixed steps
  ``combine_cards`` and ``text2workspace``. A command is a string with ``str.format`` placeholders, or a callable
  ``(task, ctx) -> str | list[str]`` (e.g. for one command per POI); the strings a callable returns are formatted with
  ``ctx`` as well, so literal braces must be doubled. ``options`` (dict, optional) has the keys ``after``: the steps
  whose htcondor jobs must have finished before the step runs (``[]``: none, the step runs right away; without it, a
  step waits for all submitted jobs), and ``htcondor`` (bool): with ``--combine-jobs htcondor``, each command of the
  step runs as one job of one htcondor cluster (e.g. a script split into parts), locally they run one after another.
  Placeholders (keys of ``ctx``):

  - ``{workspace}``: ``workspace.root``, ``{card}``: ``datacard.txt`` (the combined card),
  - ``{pois}``: comma-separated POIs, ``{pois_space}``: space-separated POIs (``ctx["pois_list"]``: the list, for
    callables; ``ctx["freeze_list"]``: the frozen parameters),
  - ``{set_pois}``: ``--setParameters <poi>=1,...`` (POIs and frozen parameters), ``{redefine}``:
    ``--redefineSignalPOIs <pois>``, ``{freeze}``: ``--freezeParameters <freeze>`` (empty without ``freeze``),
    ``{ranges}``: ``--setParameterRanges <p>=<min>,<max>:...`` (empty without ``ranges``),
  - ``{asimov}``: ``-t -1`` (empty with ``--unblind``),
  - ``{parallel}``: the ``--n-parallel`` value,
  - ``{jobs}``: how a ``combineTool.py`` command runs its combine fits: ``--parallel <n-parallel>`` with
    ``--combine-jobs local``, ``--job-mode condor --task-name <step> --dry-run`` with ``--combine-jobs htcondor``
    (see below),
  - ``{scripts}``: ``analysis_inst.x.combine_scripts_dir`` (env vars expanded), for analysis scripts,
  - ``{postfit_shapes}``: ``postfit_shapes.root``, the pre- and postfit shapes in the CombineHarvester layout that
    :py:class:`PlotPostFit` reads (a config needs a step named ``postfit_shapes``; the file may be written by it or by
    later steps, e.g. a merge of per-bin parts).

All commands run in the output directory. Each step logs to ``logs/<step>.log``, all commands are written to
``commands.sh`` (to reproduce the result by hand inside the sandbox; with ``--combine-jobs htcondor`` its combineTool
lines only write the condor files), and ``done.json`` (steps, return codes, durations) is written last and marks the
task as complete; a failed run keeps the directory for debugging.

The task itself runs locally only (local outputs, the CMSSW sandbox is not bundled for remote jobs). ``--unblind``
drops ``-t -1`` and requires an inference model without blinded categories (``data_from_processes``).

With ``--combine-jobs htcondor`` (default: law.cfg ``[analysis] combine_jobs``, else ``local``), the fits of the
``combineTool.py`` commands with ``{jobs}`` run as htcondor jobs, one job per combine command: combineTool writes
``condor_<step>.{sh,sub}`` in the output directory (``--dry-run``), the task adapts the submit file (no htcondor file
transfer, ``initialdir``, memory, ``batch_name``, law.cfg ``combine_htcondor_requirements``; failed jobs are held, not
released), submits it and goes on with the next step. Steps wait for jobs as given by their ``after`` option, and the
task waits for all jobs at the end; a failed or held job removes all jobs of the task and fails it, as does an
interrupt or SIGTERM of the task; jobs left over from an earlier run in the same directory are removed at the start.
The job outputs (``.out``, ``.err``) are appended to ``logs/<step>.log``, the htcondor files are moved to
``logs/condor/<step>/``. The jobs run in place: the worker nodes must see the output directory and the CMSSW area of
the combine sandbox under the same paths (shared file system). For steps with the option ``htcondor``, the task writes
``condor_<step>.{sh,sub}`` itself, with the job setup of combineTool.

``--rerun-steps a,b`` reruns only these steps in the output directory of an earlier run that failed (e.g. in its last
step, after hours of fits): the directory and its outputs are kept, the other steps are not run and are marked as
skipped in ``done.json``. The kept outputs must fit the current commands of the rerun steps.
"""

from __future__ import annotations

import glob
import os
import re
import shlex
import signal
import subprocess
import threading
import time

import law
import luigi
import order as od

from columnflow.tasks.framework.base import Requirements
from columnflow.tasks.framework.decorators import view_output_plots
from columnflow.tasks.framework.inference import _SerializeInferenceModelBase
from columnflow.tasks.framework.mixins import (
    CalibratorClassesMixin, SelectorClassMixin, ReducerClassMixin, ProducerClassesMixin, MLModelsMixin,
    HistProducerClassMixin, DatasetsProcessesMixin,
)
from columnflow.tasks.framework.remote import RemoteWorkflow
from columnflow.tasks.cms.inference import CreateDatacards
from columnflow.tasks.cms.plotting import _PlotPostfitFromModel, PlotPostfitFromModel1D
from columnflow.tasks.histograms import MergeHistograms
from columnflow.cms_util import HarvesterShapes
from columnflow.hist_util import create_hist_from_variables
from columnflow.util import DotDict, maybe_import
from columnflow.types import Any, Callable

np = maybe_import("numpy")


logger = law.logger.get_logger(__name__)

default_combine_sandbox = law.config.get_expanded(
    "analysis",
    "combine_sandbox",
    "bash::$CF_BASE/sandboxes/cmssw_combine.sh",
)
default_combine_jobs = law.config.get_expanded("analysis", "combine_jobs", "local")
default_combine_htcondor_requirements = law.config.get_expanded("analysis", "combine_htcondor_requirements", "")


class CombineFits(_SerializeInferenceModelBase):

    task_namespace = "cf.cms"

    # as CreateDatacards (instances resolved like for the histograms)
    resolution_task_cls = MergeHistograms

    combine_config = luigi.Parameter(
        default=law.NO_STR,
        description="name of the combine config in analysis_inst.x.combine_configs; default: "
        "analysis_inst.x.default_combine_config",
    )
    unblind = luigi.BoolParameter(
        default=False,
        description="fit the data instead of the Asimov dataset (no '-t -1'); default: False",
    )
    n_parallel = luigi.IntParameter(
        default=8,
        significant=False,
        description="number of parallel fits for commands that support it ('{parallel}', '{jobs}' with "
        "--combine-jobs local); default: 8",
    )
    combine_jobs = luigi.ChoiceParameter(
        default=default_combine_jobs,
        choices=("htcondor", "local"),
        significant=False,
        description="where the fits of the combineTool commands with '{jobs}' run: as htcondor jobs or locally with "
        f"--n-parallel processes; default: law.cfg [analysis] combine_jobs or 'local' ('{default_combine_jobs}')",
    )
    htcondor_memory = luigi.IntParameter(
        default=2000,
        significant=False,
        description="memory requested per htcondor job in MB; default: 2000",
    )
    poll_interval = luigi.FloatParameter(
        default=60.0,
        significant=False,
        description="seconds between two status queries of the htcondor jobs; default: 60",
    )
    rerun_steps = law.CSVParameter(
        default=(),
        significant=False,
        description="rerun only these steps in the existing output directory of an earlier, failed run (its outputs "
        "are kept, the other steps are skipped); default: empty (fresh run of all steps)",
    )
    combine_sandbox = luigi.Parameter(
        default=default_combine_sandbox,
        significant=False,
        description="sandbox in which the combine commands are run; default: law.cfg [analysis] combine_sandbox or "
        "'bash::$CF_BASE/sandboxes/cmssw_combine.sh'",
    )

    # upstream requirements
    reqs = Requirements(
        RemoteWorkflow.reqs,
        CreateDatacards=CreateDatacards,
    )

    # file of the pre- and postfit shapes ('{postfit_shapes}'), read by PlotPostFit
    postfit_shapes_file = "postfit_shapes.root"

    # value of '{jobs}' with --combine-jobs htcondor, replaced per command (the task name is the step's log name)
    jobs_token = "@CF_COMBINE_JOBS@"

    # lines of combineTool's condor submit file dropped by the task: the release of held (failed) jobs, a held job fails
    # the task
    condor_drop_prefixes = ("periodic_release", "# Periodically")

    @classmethod
    def resolve_combine_config(cls, params: dict[str, Any]) -> dict[str, Any]:
        """
        Sets the default combine config of the analysis in *params* and checks that it exists.
        """
        if (analysis_inst := params.get("analysis_inst")):
            if params.get("combine_config") in (None, law.NO_STR):
                params["combine_config"] = analysis_inst.x("default_combine_config", law.NO_STR)
            configs = analysis_inst.x("combine_configs", {})
            if params["combine_config"] in (None, law.NO_STR):
                raise ValueError("no --combine-config given and no analysis_inst.x.default_combine_config set")
            if params["combine_config"] not in configs:
                raise ValueError(
                    f"combine config '{params['combine_config']}' not in analysis_inst.x.combine_configs, "
                    f"available: {', '.join(configs) or 'none'}",
                )
        return params

    @classmethod
    def resolve_param_values_pre_init(cls, params: dict[str, Any]) -> dict[str, Any]:
        params = super().resolve_param_values_pre_init(params)
        return cls.resolve_combine_config(params)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # local outputs and a sandbox that is not bundled for remote jobs
        if self.effective_workflow != "local":
            raise ValueError(f"{self.task_family} only supports --workflow local, got '{self.effective_workflow}'")

    def create_branch_map(self):
        # dummy branch map
        return {0: None}

    def workflow_requires(self):
        reqs = super().workflow_requires()
        reqs["datacards"] = self.reqs.CreateDatacards.req(self)
        return reqs

    def requires(self):
        return self.reqs.CreateDatacards.req(self)

    @property
    def combine_config_inst(self) -> DotDict:
        # existence checked in resolve_param_values_pre_init
        return DotDict.wrap(self.analysis_inst.x.combine_configs[self.combine_config])

    def output(self):
        parts = ["combine", self.combine_config]
        if (hooks_repr := self.hist_hooks_repr):
            parts.append(f"hooks_{hooks_repr}")
        if self.unblind:
            parts.append("unblinded")
        name = "__".join(parts)
        return {
            "dir": self.local_target(name, dir=True),
            "done": self.local_target(f"{name}__done.json"),
        }

    def _context(self, cfg: DotDict) -> dict[str, Any]:
        pois = list(cfg.get("pois", []))
        freeze = list(cfg.get("freeze", []))
        ranges = dict(cfg.get("ranges", {}))
        scripts = self.analysis_inst.x("combine_scripts_dir", "")
        return {
            "workspace": "workspace.root",
            "card": "datacard.txt",
            "pois_list": pois,
            "freeze_list": freeze,
            "pois": ",".join(pois),
            "pois_space": " ".join(pois),
            "set_pois": f"--setParameters {','.join(f'{p}=1' for p in pois + freeze)}" if pois + freeze else "",
            "redefine": f"--redefineSignalPOIs {','.join(pois)}" if pois else "",
            "freeze": f"--freezeParameters {','.join(freeze)}" if freeze else "",
            "ranges": (
                f"--setParameterRanges {':'.join(f'{p}={lo:g},{hi:g}' for p, (lo, hi) in ranges.items())}"
                if ranges else ""
            ),
            "asimov": "" if self.unblind else "-t -1",
            "parallel": self.n_parallel,
            "jobs": self.jobs_token if self.combine_jobs == "htcondor" else f"--parallel {self.n_parallel}",
            "scripts": os.path.expandvars(os.path.expanduser(scripts)),
            "postfit_shapes": self.postfit_shapes_file,
        }

    def _build_commands(self, step: str | Callable, ctx: dict[str, Any]) -> list[str]:
        cmds = step(self, ctx) if callable(step) else step
        cmds = [cmds] if isinstance(cmds, str) else list(cmds)
        return [cmd.format(**ctx).strip() for cmd in cmds]

    def _write_condor(self, work_path: str, log_name: str, cmds: list[str], env: dict[str, str]) -> None:
        """
        Writes ``condor_<log_name>.{sh,sub}`` in *work_path* for the commands *cmds*, one job each, with the job setup
        of combineTool's condor mode (the CMSSW environment of the combine sandbox).
        """
        lines = [
            "#!/bin/sh",
            "ulimit -s unlimited",
            "set -e",
            f"cd {shlex.quote(os.path.join(env['CMSSW_BASE'], 'src'))}",
            f"export SCRAM_ARCH={env['SCRAM_ARCH']}",
            "source /cvmfs/cms.cern.ch/cmsset_default.sh",
            "eval `scramv1 runtime -sh`",
            f"cd {shlex.quote(work_path)}",
            "",
        ]
        for i, cmd in enumerate(cmds):
            lines += [f"if [ $1 -eq {i} ]; then", f"  {cmd}", "fi"]
        sh_path = os.path.join(work_path, f"condor_{log_name}.sh")
        with open(sh_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(sh_path, 0o755)

        with open(os.path.join(work_path, f"condor_{log_name}.sub"), "w") as f:
            f.write(
                f"executable = condor_{log_name}.sh\n"
                "arguments = $(ProcId)\n"
                f"output = {log_name}.$(ClusterId).$(ProcId).out\n"
                f"error = {log_name}.$(ClusterId).$(ProcId).err\n"
                f"log = {log_name}.$(ClusterId).log\n"
                "on_exit_hold = (ExitBySignal == True) || (ExitCode != 0)\n"
                f"queue {len(cmds)}\n",
            )

    def _remove_condor_files(self, work_path: str, log_name: str) -> None:
        """
        Removes ``condor_<log_name>.{sh,sub}`` left in *work_path* by an earlier, failed run (--rerun-steps), so that
        only files written by this run are submitted.
        """
        for ext in ("sh", "sub"):
            path = os.path.join(work_path, f"condor_{log_name}.{ext}")
            if os.path.exists(path):
                os.remove(path)

    def _submit_condor(self, work_path: str, step_name: str, log_name: str) -> dict[str, Any] | None:
        """
        Adapts and submits ``condor_<log_name>.sub`` written by combineTool in *work_path*, if it exists, and returns
        the record of the submitted cluster.
        """
        sub_path = os.path.join(work_path, f"condor_{log_name}.sub")
        if not os.path.exists(sub_path):
            return None

        # replace combineTool's hold-and-release of failed jobs (a failed job fails the task), and add the settings of
        # jobs that run in place on the shared file system
        with open(sub_path) as f:
            lines = [line for line in f.read().splitlines() if not line.strip().startswith(self.condor_drop_prefixes)]
        queue_idx = next(i for i, line in enumerate(lines) if line.strip().startswith("queue"))
        n_jobs = int(lines[queue_idx].split()[1])
        if n_jobs == 0:
            logger.warning(f"combine step '{log_name}' has no fits, nothing submitted")
            return None
        extra = [
            "should_transfer_files = NO",
            f"initialdir = {work_path}",
            f"request_memory = {self.htcondor_memory}",
            f"batch_name = {self.task_family}_{self.combine_config}_{log_name}",
        ]
        if default_combine_htcondor_requirements:
            extra.append(f"requirements = {default_combine_htcondor_requirements}")
        lines[queue_idx:queue_idx] = extra
        with open(sub_path, "w") as f:
            f.write("\n".join(lines) + "\n")

        code, out, err = law.util.interruptable_popen(
            ["condor_submit", "-terse", os.path.basename(sub_path)],
            cwd=work_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # -terse prints "<cluster>.<first proc> - <cluster>.<last proc>"
        m = re.search(r"(\d+)\.\d+\s*-\s*\d+\.\d+", out or "")
        if code != 0 or not m:
            raise Exception(f"submission of {sub_path} failed with exit code {code}:\n{out}\n{err}")
        cluster = m.group(1)
        self.publish_message(f"submitted {n_jobs} htcondor job(s) of step '{log_name}' (cluster {cluster})")

        return {
            "step": step_name,
            "log_name": log_name,
            "cluster": cluster,
            "job_ids": [f"{cluster}.{i}" for i in range(n_jobs)],
            "finished": set(),
            "t0": time.perf_counter(),
        }

    def _condor_log_success(self, rec: dict[str, Any], job_id: str, work_path: str) -> bool:
        """
        Returns whether the htcondor user log of the cluster of *rec* in *work_path* reports a normal termination with
        return value 0 of *job_id*.
        """
        cluster, proc = job_id.split(".")
        event = f"005 ({int(cluster):03d}.{int(proc):03d}.000)"
        # the user log of combineTool's and of our own submit files: <log_name>.<cluster>.log
        path = os.path.join(work_path, f"{rec['log_name']}.{cluster}.log")
        if not os.path.exists(path):
            return False
        with open(path) as f:
            lines = f.read().splitlines()
        return any(
            line.startswith(event) and "Normal termination (return value 0)" in lines[i + 1]
            for i, line in enumerate(lines[:-1])
        )

    def _wait_condor(self, records: list[dict[str, Any]], pending: list[dict[str, Any]], work_path: str) -> None:
        """
        Waits until the htcondor jobs of *records* have finished. All clusters in *pending* are queried, so that a
        failed job of any of them raises an exception right away; finished clusters are removed from *pending*.
        """
        if not records:
            return
        law.contrib.load("htcondor")
        manager = law.htcondor.HTCondorJobManager()
        last_msg = None
        while True:
            # jobs seen finished are not queried again: the schedd history of this site loses finished jobs after a few
            # hours (2026-12-04: a job finished 7 h earlier was "not found" and failed the task)
            open_ids = [job_id for rec in pending for job_id in rec["job_ids"] if job_id not in rec["finished"]]
            data = manager.query(open_ids, silent=True) if open_ids else {}
            if data is None:
                # the query itself failed, try again later
                logger.warning("query of the htcondor jobs failed, retrying")
                time.sleep(self.poll_interval)
                continue

            states = []
            for rec in list(pending):
                jobs = [data[job_id] for job_id in rec["job_ids"] if job_id not in rec["finished"]]
                for job in jobs:
                    if job["status"] == manager.FAILED and self._condor_log_success(rec, job["job_id"], work_path):
                        # not found in the queue nor the history, but terminated normally according to the job log
                        job["status"] = manager.FINISHED
                    if job["status"] == manager.FINISHED:
                        rec["finished"].add(job["job_id"])
                failed = [job for job in jobs if job["status"] == manager.FAILED]
                if failed:
                    errs = "\n".join(
                        f"  {job['job_id']} (code {job['code']}): {job['error']}, see {work_path}/"
                        f"{rec['log_name']}.{job['job_id']}.err"
                        for job in failed[:10]
                    )
                    raise Exception(
                        f"{len(failed)} htcondor job(s) of combine step '{rec['log_name']}' failed:\n{errs}",
                    )
                n_done = len(rec["finished"])
                if n_done == len(rec["job_ids"]):
                    self._finish_condor(rec, work_path)
                    pending.remove(rec)
                    continue
                n_run = sum(job["status"] == manager.RUNNING for job in jobs)
                n_idle = len(rec["job_ids"]) - n_done - n_run
                states.append(f"{rec['log_name']}: {n_done} done, {n_run} running, {n_idle} idle")

            if not any(rec in pending for rec in records):
                return
            msg = "waiting for htcondor jobs; " + "; ".join(states)
            if msg != last_msg:
                self.publish_message(msg)
                last_msg = msg
            time.sleep(self.poll_interval)

    def _finish_condor(self, rec: dict[str, Any], work_path: str) -> None:
        """
        Appends the job outputs of the finished cluster *rec* to ``logs/<log_name>.log`` and moves its htcondor files to
        ``logs/condor/<log_name>/``.
        """
        log_name, cluster = rec["log_name"], rec["cluster"]
        duration = round(time.perf_counter() - rec["t0"], 1)
        rec["result"]["duration_jobs"] = duration
        self.publish_message(f"htcondor jobs of step '{log_name}' (cluster {cluster}) finished after {duration} s")

        with open(os.path.join(work_path, "logs", f"{log_name}.log"), "a") as log:
            for job_id in rec["job_ids"]:
                for ext in ("out", "err"):
                    path = os.path.join(work_path, f"{log_name}.{job_id}.{ext}")
                    if os.path.exists(path):
                        with open(path) as f:
                            log.write(f"\n===== htcondor job {job_id} (std{ext}) =====\n{f.read()}")

        condor_dir = os.path.join(work_path, "logs", "condor", log_name)
        os.makedirs(condor_dir, exist_ok=True)
        files = glob.glob(os.path.join(work_path, f"{log_name}.{cluster}.*"))
        files += [os.path.join(work_path, f"condor_{log_name}.{ext}") for ext in ("sh", "sub")]
        for path in files:
            if os.path.exists(path):
                # replace the files of an earlier run of the step (--rerun-steps)
                os.replace(path, os.path.join(condor_dir, os.path.basename(path)))

    def _cancel_condor(self, pending: list[dict[str, Any]]) -> None:
        """
        Removes the htcondor clusters in *pending*.
        """
        for rec in pending:
            logger.warning(f"removing htcondor cluster {rec['cluster']} of combine step '{rec['log_name']}'")
            law.util.interruptable_popen(
                ["condor_rm", rec["cluster"]],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

    # no safe_output: a failed run keeps its directory (logs) for debugging, done.json marks completeness
    @law.decorator.log
    def run(self):
        cfg = self.combine_config_inst
        ctx = self._context(cfg)
        outputs = self.output()

        # an unblinded fit needs real data in the cards
        blinded = [cat.name for cat in self.inference_model_inst.categories if cat.data_from_processes]
        if self.unblind and blinded:
            raise ValueError(
                f"--unblind with inference model '{self.inference_model}', whose categories {', '.join(blinded)} have "
                "data_obs from processes (blinded)",
            )

        # fresh work dir (the output directory itself), or the one of an earlier run with --rerun-steps; htcondor jobs
        # of an earlier run in it (e.g. a killed task) would still write there
        work_dir = outputs["dir"]
        rerun = set(self.rerun_steps)
        if rerun and not work_dir.exists():
            raise Exception(
                f"--rerun-steps needs the output directory of an earlier run, {work_dir.abspath} is missing",
            )
        if self.combine_jobs == "htcondor":
            law.util.interruptable_popen(
                ["condor_rm", "-constraint", f"Iwd == \"{work_dir.abspath}\""],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        work_path = work_dir.abspath
        if not rerun:
            if work_dir.exists():
                work_dir.remove()
            work_dir.touch()
            os.makedirs(os.path.join(work_path, "cards"))
            os.makedirs(os.path.join(work_path, "logs"))

        # copy the cards and shapes of all categories
        def quote(args: list[str]) -> str:
            # shell quoting, and literal braces escaped for the placeholder formatting
            return " ".join(map(shlex.quote, args)).replace("{", "{{").replace("}", "}}")

        card_args = []
        for cat_name, targets in self.input().targets.items():
            if not rerun:
                for key in ("card", "shapes"):
                    targets[key].copy_to_local(os.path.join(work_path, "cards", targets[key].basename))
            card_args.append(f"{cat_name}=cards/{targets['card'].basename}")

        # all steps: fixed ones first, then the configured ones
        t2w_args = quote(cfg.get("text2workspace", []))
        steps = [
            ("combine_cards", f"combineCards.py {quote(card_args)} > {{card}}"),
            ("text2workspace", f"text2workspace.py {{card}} -o {{workspace}} {t2w_args}"),
            *cfg.get("steps", []),
        ]

        # environment of the combine sandbox (created on first use, which installs it if needed); combineTool takes the
        # directory of its condor jobs from PWD
        with self.publish_step(f"loading combine sandbox {self.combine_sandbox} ..."):
            env = dict(law.Sandbox.new(self.combine_sandbox).env)
        env["PWD"] = work_path

        unknown = rerun - {step[0] for step in steps}
        if unknown:
            raise ValueError(f"--rerun-steps names no step of combine config '{self.combine_config}': {unknown}")

        # run them
        commands_file = os.path.join(work_path, "commands.sh")
        sandbox_script = law.Sandbox.new(self.combine_sandbox).script
        if rerun:
            with open(commands_file, "a") as f:
                f.write(f"\n# rerun of steps {', '.join(self.rerun_steps)} ({time.strftime('%Y-%m-%d %H:%M')})\n")
        else:
            with open(commands_file, "w") as f:
                f.write(
                    "#!/usr/bin/env bash\n"
                    f"# combine config '{self.combine_config}' of {self.task_family}, inference model "
                    f"'{self.inference_model}'\n"
                    f"# run inside {work_path} in the combine sandbox, e.g. in a sourced shell:\n"
                    f"#   cf_sandbox {os.path.splitext(os.path.basename(sandbox_script))[0]} bash commands.sh\n"
                    "set -e\n",
                )
            os.chmod(commands_file, 0o755)
        # a step waits for earlier steps only
        seen = set()
        for step_name, _, *step_opts in steps:
            unknown = set((step_opts[0] if step_opts else {}).get("after") or []) - seen
            if unknown:
                raise ValueError(f"option 'after' of combine step '{step_name}' names no earlier step: {unknown}")
            seen.add(step_name)

        results = []
        # submitted htcondor clusters that have not finished yet
        pending = []

        # a SIGTERM (e.g. kill of a detached law run) raises, so that the jobs are removed below
        def sigterm(signum, frame):
            raise KeyboardInterrupt(f"{self.task_family} received SIGTERM")
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, sigterm)
        except ValueError:
            # not the main thread
            prev_sigterm = None

        try:
            for step_name, step, *step_opts in steps:
                if rerun and step_name not in rerun:
                    results.append({"step": step_name, "skipped": "rerun_steps"})
                    continue
                opts = step_opts[0] if step_opts else {}
                # wait for the jobs of the steps this one needs (all without the option "after")
                after = opts.get("after")
                self._wait_condor(
                    [rec for rec in pending if after is None or rec["step"] in after],
                    pending,
                    work_path,
                )
                cmds = self._build_commands(step, ctx)
                # a step whose commands are htcondor jobs
                if opts.get("htcondor") and self.combine_jobs == "htcondor" and cmds:
                    with open(commands_file, "a") as f:
                        f.write(f"\n# {step_name} (htcondor jobs)\n" + "\n".join(cmds) + "\n")
                    open(os.path.join(work_path, "logs", f"{step_name}.log"), "w").close()
                    self._remove_condor_files(work_path, step_name)
                    self._write_condor(work_path, step_name, cmds, env)
                    result = {"step": step_name, "command": cmds, "returncode": 0, "duration": 0.0}
                    results.append(result)
                    rec = self._submit_condor(work_path, step_name, step_name)
                    rec["result"] = result
                    result.update(cluster=rec["cluster"], n_jobs=len(rec["job_ids"]))
                    pending.append(rec)
                    continue
                for i, cmd in enumerate(cmds):
                    log_name = step_name if i == 0 else f"{step_name}_{i}"
                    log_file = os.path.join("logs", f"{log_name}.log")
                    self._remove_condor_files(work_path, log_name)
                    # only combineTool commands with '{jobs}' in condor mode write condor files
                    condor_cmd = self.jobs_token in cmd
                    cmd = cmd.replace(self.jobs_token, f"--job-mode condor --task-name {log_name} --dry-run")
                    with open(commands_file, "a") as f:
                        f.write(f"\n# {log_name}\n{cmd}\n")
                    self.publish_message(f"running step '{log_name}': {cmd}")
                    t0 = time.perf_counter()
                    code = law.util.interruptable_popen(
                        f"set -o pipefail; ( {cmd} ) 2>&1 | tee {log_file}",
                        shell=True,
                        executable="/bin/bash",
                        env=env,
                        cwd=work_path,
                    )[0]
                    duration = round(time.perf_counter() - t0, 1)
                    result = {"step": log_name, "command": cmd, "returncode": code, "duration": duration}
                    results.append(result)
                    if code != 0:
                        raise Exception(
                            f"combine step '{log_name}' failed with exit code {code}, see {work_path}/{log_file}",
                        )
                    # a combineTool command in condor mode wrote a submit file instead of running the fits
                    if condor_cmd and (rec := self._submit_condor(work_path, step_name, log_name)):
                        rec["result"] = result
                        result.update(cluster=rec["cluster"], n_jobs=len(rec["job_ids"]))
                        pending.append(rec)
            self._wait_condor(list(pending), pending, work_path)
        except BaseException:
            self._cancel_condor(pending)
            raise
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

        outputs["done"].dump(
            {"combine_config": self.combine_config, "unblind": self.unblind, "steps": results},
            indent=4,
            formatter="json",
        )


class PlotPostFit(
    # upstream parameters, as _SerializeInferenceModelBase (listed first: _SerializeInferenceModelBase and
    # _PlotPostfitFromModel order HistHookMixin and InferenceModelUser differently)
    CalibratorClassesMixin,
    SelectorClassMixin,
    ReducerClassMixin,
    ProducerClassesMixin,
    MLModelsMixin,
    HistProducerClassMixin,
    # PlotBase1DWithErrorBands, ProcessPlotSettingMixin, InferenceModelUser, HistHookMixin
    _PlotPostfitFromModel,
):
    """
    Pre- or postfit plots of the shapes written by :py:class:`CombineFits` (``postfit_shapes.root``, CombineHarvester
    layout ``<model category>_{prefit,postfit}/<model process>``), one plot per category of the inference model, with
    the plot function and options of ``cf.PlotVariables1D`` (as
    :py:class:`~columnflow.tasks.cms.plotting.PlotPostfitFromModel1D`, which reads a free shapes file).

    The categories and processes come from the inference model; each model category is drawn with its config category
    and the (first, for a multi-dimensional histogram) variable of its ``config_data``. ``--processes`` (config process
    names or process groups) groups the model processes in the stack: a requested process collects the model processes
    that are it or one of its (deep) child processes; the default draws every model process. Data is the card's
    ``data_obs``, labelled "Asimov data" unless ``--unblind``. The uncertainty band is the (sampled) uncertainty of the
    total (``--uncertainty all``) or background (``bkg``) shape.

    ``--hist-hooks`` only identifies the upstream datacards, the hooks are not applied to the fitted shapes.
    """

    task_namespace = "cf.cms"

    # as CombineFits
    resolution_task_cls = MergeHistograms

    combine_config = CombineFits.combine_config
    unblind = CombineFits.unblind
    n_parallel = CombineFits.n_parallel
    combine_jobs = CombineFits.combine_jobs
    htcondor_memory = CombineFits.htcondor_memory
    poll_interval = CombineFits.poll_interval
    combine_sandbox = CombineFits.combine_sandbox

    processes = law.CSVParameter(
        default=(),
        brace_expand=True,
        description="config process names or process groups (aux 'process_groups') that group the processes of the "
        "inference model in the stack, in this order; a process collects the model processes that are it or one of "
        "its child processes; default: empty (every model process)",
    )
    prefit = PlotPostfitFromModel1D.prefit.copy(
        description="plot the prefit instead of the postfit shapes; default: False",
    )
    uncertainty = PlotPostfitFromModel1D.uncertainty.copy(
        default="all",
        description="uncertainty band: of the total ('all') or background ('bkg') shape, or 'none'; default: all",
    )
    plot_function = PlotPostfitFromModel1D.plot_function

    # disable some upstream features (as PlotPostfitFromModel1D)
    hide_stat_errors = None
    merge_stat_errors = None
    shape_norm = None

    # upstream requirements
    reqs = Requirements(
        RemoteWorkflow.reqs,
        CreateDatacards=CreateDatacards,
        CombineFits=CombineFits,
    )

    @classmethod
    def resolve_param_values(cls, params: dict[str, Any]) -> dict[str, Any]:
        params = super().resolve_param_values(params)

        # the combine config must make the shapes
        params = CombineFits.resolve_combine_config(params)
        if (analysis_inst := params.get("analysis_inst")) and params.get("combine_config") not in (None, law.NO_STR):
            steps = analysis_inst.x.combine_configs[params["combine_config"]].get("steps", [])
            if "postfit_shapes" not in [step[0] for step in steps]:
                raise ValueError(
                    f"combine config '{params['combine_config']}' has no step 'postfit_shapes' that writes "
                    f"{CombineFits.postfit_shapes_file}",
                )

        # expand process names and groups, in order (data is always drawn)
        if (processes := params.get("processes")) and params.get("config_insts"):
            processes = cls.find_config_objects(
                names=processes,
                container=params["config_insts"],
                object_cls=od.Process,
                groups_str="process_groups",
                multi_strategy="intersection",
            )
            params["processes"] = tuple(p for p in processes if p != "data")

        return params

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # the CombineFits outputs are local
        if self.effective_workflow != "local":
            raise ValueError(f"{self.task_family} only supports --workflow local, got '{self.effective_workflow}'")

        # compare --processes with the processes of the model (= those in the shapes), once (workflow)
        if self.processes and self.is_workflow():
            self.check_processes()

    def model_process_insts(self, cat_obj: DotDict) -> dict[str, od.Process]:
        """
        Model process name -> config process (first config) of the model category *cat_obj*.
        """
        config_inst = self.config_insts[0]
        return {
            proc_obj.name: config_inst.get_process(proc_obj.config_data[config_inst.name].process)
            for proc_obj in cat_obj.processes
        }

    def stack_slot(self, proc_inst: od.Process, _seen: tuple[str, ...] = ()) -> tuple[int, od.Process, set[str]] | None:
        """
        Position of the config process *proc_inst* (of a model process) in the stack given by --processes, as
        ``(index in --processes, process to draw, names of the --processes it covers)``, or None if not covered:

        1. the first requested process that is *proc_inst* or one of its parents: grouped into the requested process,
        2. else, the first requested process that is a child of *proc_inst* (the model is coarser than --processes):
           *proc_inst* is drawn in its slot,
        3. else, the slot of the config process named in the auxiliary ``stack_position_of`` of *proc_inst* or of its
           closest parent that has it (e.g. a data-driven estimate in the slot of the MC it replaces, as hist hooks do
           in ``cf.PlotVariables1D``): the process with the auxiliary is drawn there (its children are summed into it).
        """
        config_inst = self.config_insts[0]
        requested = [config_inst.get_process(name) for name in self.processes]
        for i, req_inst in enumerate(requested):
            if req_inst == proc_inst or req_inst.has_process(proc_inst, deep=True):
                return i, req_inst, {req_inst.name}
        children = [i for i, req_inst in enumerate(requested) if proc_inst.has_process(req_inst, deep=True)]
        if children:
            return children[0], proc_inst, {requested[i].name for i in children}
        # proc_inst and its parents, closest first
        lineage, queue = [], [proc_inst]
        while queue:
            inst = queue.pop(0)
            if inst not in lineage:
                lineage.append(inst)
                queue.extend(inst.parent_processes)
        for inst in lineage:
            if (other := inst.x("stack_position_of", None)) and other not in _seen:
                if (slot := self.stack_slot(config_inst.get_process(other), _seen + (inst.name,))) is not None:
                    return slot[0], inst, slot[2]
                break
        return None

    def check_processes(self) -> None:
        model_procs = {}
        for cat_obj in self.inference_model_inst.categories:
            model_procs.update(self.model_process_insts(cat_obj))

        covered = set()
        for name, proc_inst in model_procs.items():
            if (slot := self.stack_slot(proc_inst)) is None:
                logger.warning(
                    f"process '{name}' of inference model '{self.inference_model}' (in "
                    f"{CombineFits.postfit_shapes_file}, config process '{proc_inst.name}') is not covered by "
                    "--processes and is not drawn",
                )
            else:
                covered |= slot[2]
        for name in self.processes:
            if name not in covered:
                logger.warning(
                    f"process '{name}' of --processes covers no process of inference model '{self.inference_model}' "
                    f"(not in {CombineFits.postfit_shapes_file}), it is not drawn",
                )

    def create_branch_map(self):
        # one plot per model category, with the config category and (first) variable of the first config
        config_name = self.config_insts[0].name
        return [
            DotDict(
                model_category=cat_obj.name,
                category=cat_obj.config_data[config_name].category,
                variable=cat_obj.config_data[config_name].variable.split("-", 1)[0],
            )
            for cat_obj in self.inference_model_inst.categories
        ]

    def _requires(self):
        return {
            "datacards": self.reqs.CreateDatacards.req(self),
            "fits": self.reqs.CombineFits.req(self, workflow="local"),
        }

    def workflow_requires(self):
        reqs = super().workflow_requires()
        reqs.update(self._requires())
        return reqs

    def requires(self):
        return self._requires()

    @property
    def processes_repr(self) -> str:
        return DatasetsProcessesMixin._processes_repr(self.processes) if self.processes else ""

    def store_parts(self) -> law.util.InsertableDict:
        parts = super().store_parts()
        combine_repr = f"combine_{self.combine_config}" + ("__unblinded" if self.unblind else "")
        parts.insert_before("version", "combine_config", combine_repr)
        return parts

    def plot_parts(self) -> law.util.InsertableDict:
        parts = super().plot_parts()

        parts["category"] = f"cat_{self.branch_data.model_category}"
        parts["variable"] = f"var_{self.branch_data.variable}"
        parts["fit"] = "prefit" if self.prefit else "postfit"
        parts["unc"] = f"unc_{self.uncertainty}"
        if (processes_repr := self.processes_repr):
            parts["processes"] = f"proc_{processes_repr}"
        if (hooks_repr := self.hist_hooks_repr):
            parts["hook"] = f"hooks_{hooks_repr}"

        return parts

    def output(self):
        return {
            "plots": [self.target(name) for name in self.get_plot_names("plot")],
        }

    def get_plot_parameters(self, *args, **kwargs) -> dict[str, Any]:
        params = super().get_plot_parameters(*args, **kwargs)
        params.pop("hide_stat_errors", None)
        params.pop("merge_stat_errors", None)
        params.pop("shape_norm", None)
        return params

    @law.decorator.log
    @view_output_plots
    def run(self):
        import hist

        config_inst = self.config_insts[0]
        cat_obj = self.inference_model_inst.get_category(self.branch_data.model_category)
        category_inst = config_inst.get_category(self.branch_data.category)
        variable_inst = config_inst.get_variable(self.branch_data.variable).copy_shallow()
        stage = "prefit" if self.prefit else "postfit"

        # the shapes of the category
        shapes_file = self.input()["fits"]["dir"].child(CombineFits.postfit_shapes_file, type="f")
        if not shapes_file.exists():
            raise Exception(
                f"{shapes_file.abspath} not found, run {CombineFits.task_family} with a combine config that has the "
                "step 'postfit_shapes'",
            )
        all_shapes = HarvesterShapes.from_file(shapes_file.abspath, prefit=self.prefit)
        if cat_obj.name not in all_shapes:
            raise Exception(f"no {stage} shapes of category '{cat_obj.name}' in {shapes_file.abspath}")
        shapes = all_shapes[cat_obj.name]

        # model process -> config process; the shapes are made from the cards of the model
        model_procs = self.model_process_insts(cat_obj)
        if set(shapes.processes) != set(model_procs):
            self.logger.warning(
                f"processes of category '{cat_obj.name}' differ between {shapes_file.basename} "
                f"({', '.join(shapes.processes)}) and inference model '{self.inference_model}' "
                f"({', '.join(model_procs)})",
            )

        # shapes as hists of the variable with a nominal shift bin (as in PlotPostfitFromModel1D)
        def to_hist(h: hist.Hist, name: str) -> hist.Hist:
            edges = h.axes[0].edges
            # change Ghent: a category rebinned by a hist hook (e.g. ttz's rebin_edges) has a subset of the variable's
            # edges, plot it with these edges (variable_inst is a shallow copy)
            if (
                (h.axes[0].size != variable_inst.n_bins or not np.allclose(edges, variable_inst.bin_edges)) and
                all(np.isclose(variable_inst.bin_edges, edge).any() for edge in edges)
            ):
                variable_inst.binning = [float(edge) for edge in edges]
                # change Ghent: the x_labels of the fine bins do not fit any more, take those of the variable aux
                # x_labels_by_edges (edges -> labels) for these edges, else none
                if variable_inst.x_labels:
                    variable_inst.x_labels = next(
                        (
                            list(labels)
                            for aux_edges, labels in variable_inst.x("x_labels_by_edges", {}).items()
                            if len(aux_edges) == len(edges) and np.allclose(aux_edges, edges)
                        ),
                        None,
                    )
            if h.axes[0].size != variable_inst.n_bins or not np.allclose(edges, variable_inst.bin_edges):
                raise ValueError(
                    f"edges of the {stage} shape '{name}' of category '{cat_obj.name}' do not match the binning of "
                    f"variable '{variable_inst.name}'\nshape   : {h.axes[0].edges}\n"
                    f"variable: {variable_inst.bin_edges}",
                )
            h2 = create_hist_from_variables(
                variable_inst,
                categorical_axes=[("shift", "strcat", ["nominal"])],
                weight=True,
            )
            # change Ghent: a discrete_x variable gets an integer axis from its first to its last edge
            # (hist_util.add_hist_axis), which undoes the merged bins of a rebinned category; use a variable axis with
            # the edges of the shape then
            if h2.axes[variable_inst.name].size != h.axes[0].size:
                h2 = hist.Hist(
                    h2.axes["shift"],
                    hist.axis.Variable(edges, name=variable_inst.name, label=h2.axes[variable_inst.name].label),
                    storage=hist.storage.Weight(),
                )
            # values only: the variances of the shapes are fit uncertainties, which would be drawn as stat. errors
            h2.view(flow=True).value[...] = h.view(flow=True).value
            return h2

        # model processes in model order, or grouped and ordered (stable) by their slot in --processes, which is the
        # process order of cf.PlotVariables1D
        proc_hists = {}
        positions = {}
        for name, proc_inst in model_procs.items():
            if name not in shapes.processes:
                continue
            if self.processes:
                if (slot := self.stack_slot(proc_inst)) is None:
                    continue
                positions.setdefault(slot[1], slot[0])
                proc_inst = slot[1]
            h = to_hist(shapes.hist(name), name)
            proc_hists[proc_inst] = proc_hists[proc_inst] + h if proc_inst in proc_hists else h
        if self.processes:
            proc_hists = dict(sorted(proc_hists.items(), key=lambda item: positions[item[0]]))

        # data: the card's data_obs, pseudo-data (sum of the processes) in blinded models
        asimov = not self.unblind
        if asimov and not cat_obj.data_from_processes:
            self.logger.warning(
                f"category '{cat_obj.name}' has real data_obs but the fit is to Asimov data (no --unblind): data is "
                "not drawn",
            )
        else:
            proc_hists[config_inst.get_process("data")] = to_hist(shapes.data_hist, "data_obs")

        # uncertainty band
        error_kwargs = {}
        if self.uncertainty in {"bkg", "all"}:
            h_unc = shapes.background_hist if self.uncertainty == "bkg" else shapes.total_hist
            error_kwargs["custom_errors"] = h_unc.view().variance**0.5
            error_kwargs["custom_error_label"] = f"{stage.capitalize()} unc."
            error_kwargs["custom_hatch_style"] = "black"

        # copy the process instances, so that their labels and auxiliary data can be changed for plotting
        fake_root = od.Process(
            name=f"{hex(id(object()))[2:]}",
            id="+",
            processes=list(proc_hists.keys()),
        ).copy()
        process_map = {proc_inst.name: proc_inst for proc_inst in fake_root.processes.values()}
        fake_root.processes.clear()
        proc_hists = {process_map[proc_inst.name]: h for proc_inst, h in proc_hists.items()}
        if "data" in process_map:
            if asimov:
                process_map["data"].label = "Asimov data"
            # hide_stat_errors (below) is meant for the processes, whose shape errors are fit uncertainties; data keeps
            # its poisson errors (computed from the counts) in the main panel and the ratio
            process_map["data"].x.hide_stat_errors = False

        # temporarily use a merged luminosity value, assigned to the first config
        if not config_inst.has_aux("lumi_plot_lock"):
            config_inst.x.lumi_plot_lock = threading.RLock()
        lumi = sum([_config_inst.x.luminosity for _config_inst in self.config_insts])

        with law.util.patch_object(config_inst.x, "luminosity", lumi, lock=config_inst.x.lumi_plot_lock):
            fig, _ = self.call_plot_func(
                self.plot_function,
                hists=proc_hists,
                category_inst=category_inst,
                variable_insts=[variable_inst],
                config_inst=config_inst,
                shift_insts=[config_inst.get_shift("nominal")],
                hide_stat_errors=True,
                merge_stat_errors=False,
                **error_kwargs,
                **self.get_plot_parameters(),
            )

        for outp in self.output()["plots"]:
            outp.dump(fig, formatter="mpl")
