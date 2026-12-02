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
- ``steps`` (list of ``(name, command)``): commands run in order after the fixed steps ``combine_cards`` and
  ``text2workspace``. A command is a string with ``str.format`` placeholders, or a callable ``(task, ctx) -> str |
  list[str]`` (e.g. for one command per POI); the strings a callable returns are formatted with ``ctx`` as well, so
  literal braces must be doubled. Placeholders (keys of ``ctx``):

  - ``{workspace}``: ``workspace.root``, ``{card}``: ``datacard.txt`` (the combined card),
  - ``{pois}``: comma-separated POIs, ``{pois_space}``: space-separated POIs (``ctx["pois_list"]``: the list, for
    callables; ``ctx["freeze_list"]``: the frozen parameters),
  - ``{set_pois}``: ``--setParameters <poi>=1,...`` (POIs and frozen parameters), ``{redefine}``:
    ``--redefineSignalPOIs <pois>``, ``{freeze}``: ``--freezeParameters <freeze>`` (empty without ``freeze``),
    ``{ranges}``: ``--setParameterRanges <p>=<min>,<max>:...`` (empty without ``ranges``),
  - ``{asimov}``: ``-t -1`` (empty with ``--unblind``),
  - ``{parallel}``: the ``--n-parallel`` value,
  - ``{scripts}``: ``analysis_inst.x.combine_scripts_dir`` (env vars expanded), for analysis scripts,
  - ``{postfit_shapes}``: ``postfit_shapes.root``, the pre- and postfit shapes in the CombineHarvester layout that
    :py:class:`PlotPostFit` reads (written by a step named ``postfit_shapes``).

All commands run in the output directory. Each step logs to ``logs/<step>.log``, all commands are written to
``commands.sh`` (to reproduce the result by hand inside the sandbox), and ``done.json`` (steps, return codes,
durations) is written last and marks the task as complete; a failed run keeps the directory for debugging.

The task runs locally only (local outputs, the CMSSW sandbox is not bundled for remote jobs). ``--unblind`` drops
``-t -1`` and requires an inference model without blinded categories (``data_from_processes``).
"""

from __future__ import annotations

import os
import shlex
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
        description="number of parallel fits for commands that support it ('{parallel}'); default: 8",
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
            "scripts": os.path.expandvars(os.path.expanduser(scripts)),
            "postfit_shapes": self.postfit_shapes_file,
        }

    def _build_commands(self, step: str | Callable, ctx: dict[str, Any]) -> list[str]:
        cmds = step(self, ctx) if callable(step) else step
        cmds = [cmds] if isinstance(cmds, str) else list(cmds)
        return [cmd.format(**ctx).strip() for cmd in cmds]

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

        # fresh work dir (the output directory itself)
        work_dir = outputs["dir"]
        if work_dir.exists():
            work_dir.remove()
        work_dir.touch()
        work_path = work_dir.abspath
        os.makedirs(os.path.join(work_path, "cards"))
        os.makedirs(os.path.join(work_path, "logs"))

        # copy the cards and shapes of all categories
        def quote(args: list[str]) -> str:
            # shell quoting, and literal braces escaped for the placeholder formatting
            return " ".join(map(shlex.quote, args)).replace("{", "{{").replace("}", "}}")

        card_args = []
        for cat_name, targets in self.input().targets.items():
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

        # environment of the combine sandbox (created on first use, which installs it if needed)
        with self.publish_step(f"loading combine sandbox {self.combine_sandbox} ..."):
            env = law.Sandbox.new(self.combine_sandbox).env

        # run them
        commands_file = os.path.join(work_path, "commands.sh")
        sandbox_script = law.Sandbox.new(self.combine_sandbox).script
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
        results = []
        for step_name, step in steps:
            for i, cmd in enumerate(self._build_commands(step, ctx)):
                log_name = step_name if i == 0 else f"{step_name}_{i}"
                log_file = os.path.join("logs", f"{log_name}.log")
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
                results.append({"step": log_name, "command": cmd, "returncode": code, "duration": duration})
                if code != 0:
                    raise Exception(
                        f"combine step '{log_name}' failed with exit code {code}, see {work_path}/{log_file}",
                    )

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
            if "postfit_shapes" not in [name for name, _ in steps]:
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
            if h.axes[0].size != variable_inst.n_bins or not np.allclose(h.axes[0].edges, variable_inst.bin_edges):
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
