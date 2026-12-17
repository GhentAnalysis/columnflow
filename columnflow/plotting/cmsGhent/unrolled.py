# coding: utf-8

"""
unrolling a 3d histogram into 1d

Can be called as a `cf.PlotVariables1D` task with
```
--plot-function columnflow.plotting.cmsGhent.unrolled.plot_unrolled
```
and two dimensional variables, e.g.
```
--variables bjet_HT-anc_4j4b__n_btagL
```
or a three dimensional variables, e.g.
```
--variables n_jet-anc_4j4b__n_btagM-n_genjet
```
where the first variable is the one displayed on the x axis and the second one is the ancillary binning.
`x_labels` and `discrete_x=True` of the ancillary variable can be used to put labels on each of the side-by-side plots.
The tag "Ancillary region X:" is pre-pended per default; the style config key ``aux_label_prefix`` (a format string
with the 1-based region number, empty: no prefix) changes it.

For 3d variables, the third variable is the gen level variable for splitting the processes.
Per default all processes are merged along the third axis, unless they are specified in the general options:
```
--general-settings split_processes=ttbb+ttcc
```
The labels of the split processes are updated based on the `x_labels` of the gen level observable.

The nominal and shifted histograms of a 2d variable (sum of all processes, one panel per bin of the second variable) are
drawn by `plot_shifted_variable_unrolled`, e.g. in a `cf.PlotShiftedVariablesPerShift1D` task with
```
--variables lepton_pt-lepton_flavour
--plot-function columnflow.plotting.cmsGhent.unrolled.plot_shifted_variable_unrolled
```

"""

from __future__ import annotations

from collections import OrderedDict

import law
import order as od

from columnflow.util import maybe_import
from columnflow.plotting.plot_all import (
    draw_stat_error_bands, draw_hist, draw_errorbars, draw_stack, draw_syst_error_bands, draw_profile,
)
from columnflow.plotting.plot_util import (
    prepare_stack_plot_config,
    prepare_style_config,
    remove_residual_axis,
    apply_variable_settings,
    apply_process_settings,
    apply_process_scaling,
    apply_density,
    remove_negative_contributions,
    apply_ax_kwargs,
    get_cms_label,
    get_position,
)
from columnflow.hist_util import add_missing_shifts, sum_hists
from columnflow.types import TYPE_CHECKING

np = maybe_import("numpy")
if TYPE_CHECKING:
    hist = maybe_import("hist")
    plt = maybe_import("matplotlib.pyplot")


def change_saturation(hls, saturation_factor):
    import colorsys

    # Convert back to RGB
    new_rgb = colorsys.hls_to_rgb(hls[0], hls[1], saturation_factor)
    return new_rgb


def get_new_colors(original_color, n_new_colors=2):
    import colorsys

    # Convert RGB to HLS
    hls = colorsys.rgb_to_hls(*original_color)

    # space new saturation values equally between 0.2 and 0.8
    new_sat = np.linspace(min(hls[2], 0.1), 1.0, n_new_colors)[::-1]

    return [change_saturation(hls, sat) for sat in new_sat]


def unroll_2d_hists(hists, y_variable_inst):
    unrolled_hists = []
    first = True
    for process in hists:
        hist = hists[process]

        y_variable_index = hist.axes.name.index(y_variable_inst.name)
        if first:
            # add the aux binning to the unrolled hist list
            # todo should also access the custom bin labels here
            n_aux = hist.shape[y_variable_index]
            for iaux in range(n_aux):
                unrolled_hists.append(OrderedDict())

            # get the aux variable for return
            aux_bins = hist.axes[y_variable_index]
            first = False

        # loop over aux bins and slice histogram into 1D hists
        for iaux in range(n_aux):
            sliced_hist = hist[{aux_bins.name: iaux}]
            sliced_hist.name = hist.axes[0].name
            sliced_hist.label = hist.axes[0].label
            unrolled_hists[iaux][process] = sliced_hist

    return aux_bins, unrolled_hists


def unroll_3d_hists(hists, split_processes, gen_variable, density):
    unrolled_hists = []
    first = True
    for process in hists:
        hist = hists[process]
        if first:
            # add the aux binning to the unrolled hist list
            # todo should also access the custom bin labels here
            n_aux = hist.shape[1]
            n_gen = hist.shape[2]
            for iaux in range(n_aux):
                unrolled_hists.append(OrderedDict())

            # get the aux variable for return
            aux_bins = hist.axes[1]
            first = False

        # splitting processes in gen bins
        if process.name in split_processes:
            # split by 3rd axis
            split_hists = [hist[:, :, i] for i in range(n_gen)]

            # new array of processes
            processes = [process.copy() for i in range(n_gen)]

            # new colors as gradient from original
            new_colors = get_new_colors(process.color, n_gen)

            # labelling and naming of new processes
            for i, p in enumerate(processes):
                p.name = f"{p.name}_bin{i}"
                p.color = new_colors[i]
                if bin_labels := gen_variable.x_labels:
                    if len(bin_labels) > i:
                        bin_label = f"[{bin_labels[i]}]"
                    else:
                        bin_label = "[overflow]"
                else:
                    bin_label = f"[gen bin {i}]"
                p.label = f"{p.label} {bin_label}"

        else:
            # other processes are just merged along 3rd axis
            split_hists = [hist.project(0, 1)]
            processes = [process]

        for sub_process, split_hist in zip(processes, split_hists):
            # loop over aux bins and slice histogram into 1D hists
            for iaux in range(n_aux):
                sliced_hist = split_hist[:, iaux]
                sliced_hist.name = split_hist.axes[0].name
                sliced_hist.label = split_hist.axes[0].label
                if density:
                    sliced_hist /= sliced_hist.axes[0].widths
                unrolled_hists[iaux][sub_process] = sliced_hist

    return aux_bins, unrolled_hists


def plot_unrolled(
    hists: OrderedDict,
    config_inst: od.Config,
    category_inst: od.Category,
    variable_insts: list[od.Variable],
    shift_insts: list[od.Shift] | None,
    style_config: dict | None = None,
    density: bool | None = False,
    shape_norm: bool | None = False,
    yscale: str | None = "",
    hide_errors: bool | None = None,
    process_settings: dict | None = None,
    variable_settings: dict | None = None,
    **kwargs,
) -> plt.Figure:
    # remove shift axis from histograms
    if len(shift_insts) == 1:
        # when there is exactly one shift bin, we can remove the shift axis
        remove_residual_axis(hists, "shift")

    x_variable_inst = variable_insts[0]
    y_variable_inst = variable_insts[1]

    hists, variable_style_config = apply_variable_settings(hists, variable_insts, variable_settings)
    hists, process_style_config = apply_process_settings(hists, process_settings)
    if len(variable_insts) == 3:
        # get the processes to be split along the third dimension
        split_processes = kwargs.get("split_processes", "").split("+")
        aux_dimension, hists = unroll_3d_hists(hists, split_processes, variable_insts[2], density)
    elif len(variable_insts) == 2:
        aux_dimension, hists = unroll_2d_hists(hists, y_variable_inst)
    else:
        raise AssertionError(
            "columnflow.plotting.cmsGhent.unrolled.plot_unrolled need 2d or 3d variables, "
            f"but a {len(variable_insts)}d variable has been provided",
        )

    # set up style config
    default_style_config = prepare_style_config(
        config_inst=config_inst,
        variable_inst=x_variable_inst,
        category_inst=category_inst,
        density=density,
        shape_norm=shape_norm,
        yscale=yscale,
    )
    style_config = law.util.merge_dicts(default_style_config, style_config, deep=True)

    if shape_norm:
        style_config["ax_cfg"]["ylabel"] = r"$\Delta N/N$"

    if density:
        unit = x_variable_inst.unit
        style_config["ax_cfg"]["ylabel"] = f"Entries / {unit}" if unit else "Entries / unit"

    # one stack plot config per panel
    plot_configs = [
        prepare_stack_plot_config(hist, shift_insts=shift_insts, shape_norm=shape_norm, **kwargs)
        for hist in hists
    ]

    return draw_unrolled(plot_configs, x_variable_inst, y_variable_inst, style_config, **kwargs)


def draw_unrolled(
    plot_configs: list[dict],
    x_variable_inst: od.Variable,
    y_variable_inst: od.Variable,
    style_config: dict,
    aux_labels: list[str] | None = None,
    **kwargs,
) -> tuple[plt.Figure, tuple]:
    """
    Draws one panel (and ratio panel) per bin of *y_variable_inst*, side by side, from the per-panel *plot_configs*
    (entries as for :py:func:`columnflow.plotting.plot_all.plot_all`). *aux_labels* are the panel annotations (default:
    the ``x_labels`` of *y_variable_inst*).
    """
    import mplhep
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    skip_ratio = kwargs.get("skip_ratio", False)

    # invoke all plots methods
    plot_methods = {
        func.__name__: func
        for func in [
            draw_stat_error_bands, draw_syst_error_bands, draw_stack, draw_hist, draw_profile,
            draw_errorbars,
        ]
    }

    # use CMS plotting style
    plt.style.use(mplhep.style.CMS)

    # get some general settings from the reco variable
    discrete_x = x_variable_inst.discrete_x
    x_labels = x_variable_inst.x_labels

    # create (2, n_aux) canvas
    figsize = (16, 10)
    if not skip_ratio:
        fig, x = plt.subplots(2, y_variable_inst.n_bins, figsize=figsize,
                              gridspec_kw=dict(height_ratios=[3, 1], hspace=0, wspace=0),
                              sharex="col", sharey="row")
        (axes, raxes) = x
    else:
        fig, axes = plt.subplots(1, y_variable_inst.n_bins, figsize=figsize,
                    gridspec_kw=dict(wspace=0),
                    sharey="row")
        x = (axes, )
    if y_variable_inst.n_bins == 1:
        axes = [axes]
        if not skip_ratio:
            raxes = [raxes]

    for i, plot_config in enumerate(plot_configs):
        ax = axes[i]

        for key, cfg in plot_config.items():
            if "method" not in cfg:
                raise ValueError(f"no method given in plot_cfg entry {key}")
            method = cfg["method"]

            if "hist" not in cfg:
                raise ValueError(f"no histogram(s) given in plot_cfg entry {key}")
            h = cfg["hist"]
            kw = cfg.get("kwargs", {})
            plot_methods[method](ax, h, **kw)
            if (not skip_ratio) & (method != "draw_stack"):
                # take ratio_method if the ratio plot requires a different plotting method
                method = cfg.get("ratio_method", method)
                rkw = cfg.get("ratio_kwargs", {})
                plot_methods[method](raxes[i], h, **rkw)

    # some options to be used below
    magnitudes = kwargs.get("magnitudes", 3)
    whitespace_fraction = kwargs.get("whitespace_fraction", 0.15)
    skip_legend = kwargs.get("skip_legend", False)
    cms_label = kwargs.get("cms_label", "pre")

    # axis styling
    ax_kwargs = {
        "ylabel": "Counts",
        "xlabel": "variable",
        "yscale": "linear",
    }

    log_y = style_config.get("ax_cfg", {}).get("yscale", "linear") == "log"

    ax_ymin = ax.get_ylim()[1] / 10 ** magnitudes if log_y else 0.0000001
    ax_ymax = get_position(ax_ymin, ax.get_ylim()[1],
                           factor=1 / (1 - whitespace_fraction),
                           logscale=log_y)

    ax_kwargs.update({"ylim": (ax_ymin, ax_ymax)})

    if x_labels:
        edges = x_variable_inst.bin_edges
        tx = (np.array(edges[1:]) + np.array(edges[:-1])) / 2.
        style_config["ax_cfg"]["xticks"] = tx
        if len(x_labels) == len(tx):
            style_config["ax_cfg"]["xticklabels"] = x_labels

    # prioritize style_config ax settings
    ax_kwargs.update(style_config.get("ax_cfg", {}))
    if log_y:
        ax_kwargs["yscale"] = "log"

    # ax configs that can not be handled by ax.set
    minorxticks = ax_kwargs.pop("minorxticks", None)
    minoryticks = ax_kwargs.pop("minoryticks", None)
    if discrete_x:
        minorxticks = []

    for ax in axes:
        this_kwargs = ax_kwargs.copy()

        # x label only for last ax
        if not ax == axes[-1]:
            this_kwargs["xlabel"] = None

        # y label only for first ax
        if not ax == axes[0]:
            this_kwargs["ylabel"] = None

        # apply axis kwargs
        apply_ax_kwargs(ax, this_kwargs)

        if minorxticks is not None:
            ax.set_xticks(minorxticks, minor=True)
        if minoryticks is not None:
            ax.set_xticks(minoryticks, minor=True)

    if not skip_ratio:
        rax_kwargs = {
            "ylim": (0.72, 1.28),
            "ylabel": "Ratio",
            "xlabel": "Variable",
            "yscale": "linear",
        }
        rax_kwargs.update(style_config.get("rax_cfg", {}))
        for rax in raxes:
            this_kwargs = rax_kwargs.copy()

            # hard coded line at 1
            rax.axhline(y=1.0, linestyle="dashed", color="gray")

            # x label only for last ax
            if not rax == raxes[-1]:
                this_kwargs["xlabel"] = None

            # y label only for first ax
            if not rax == raxes[0]:
                this_kwargs["ylabel"] = None

            apply_ax_kwargs(rax, this_kwargs)

        fig.align_ylabels()

    # legend
    if not skip_legend:
        # resolve legend kwargs
        legend_kwargs = {
            "borderaxespad": 0.,
            "title_fontsize": 18,
            "alignment": "left",
            "labelspacing": 0.2,
        }
        legend_kwargs.update(style_config.get("legend_cfg", {}))

        # overwrite some forced options for this plotting style
        legend_kwargs["ncol"] = 1
        legend_kwargs["loc"] = "upper left"
        legend_kwargs["fontsize"] = 20

        # retreive legend handles and labels from last upper plot
        handles_all, labels_all = axes[-1].get_legend_handles_labels()
        handles, labels = [], []
        current_label = []
        current_handle = []
        proc = None
        for i, (lab, han) in enumerate(zip(labels_all, handles_all)):
            if "[" in lab and "]" in lab:
                base = lab.split("[")[0]
                next_label = None
                if not (han == handles[-1]):
                    next_label = labels_all[i + 1]

                if (proc is None) or (base == proc):
                    current_label.append(lab)
                    current_handle.append(han)
                    proc = base

                if (next_label is None) or not (base in next_label):
                    handles.append(current_handle[0])
                    labels.append(current_label[0])
                    if len(current_handle) > 2:
                        mid = int(len(current_handle) / 2)
                        handles.append(current_handle[mid])
                        labels.append("...")
                    if len(current_handle) > 1:
                        handles.append(current_handle[-1])
                        labels.append(current_label[-1])
                    current_handle = []
                    current_label = []
                    proc = None
            else:
                proc = None
                current_label, current_handle = [], []
                handles.append(han)
                labels.append(lab)

        # assime all `StepPatch` objects are part of MC stack
        in_stack = [
            isinstance(handle, mpl.patches.StepPatch)
            for handle in handles
        ]

        # reverse order of entries that are part of the stack
        if any(in_stack):
            def shuffle(entries, mask):
                entries = np.array(entries, dtype=object)
                entries[mask] = entries[mask]
                return list(entries)

            handles = shuffle(handles, in_stack)
            labels = shuffle(labels, in_stack)

        # make legend using ordered handles/labels
        title = style_config.get("annotate_cfg", {}).get("text", None)
        axes[-1].legend(handles, labels, title=title,
                        bbox_to_anchor=(1., 1.), **legend_kwargs)
        fig.subplots_adjust(right=0.8)

    # custom annotation
    log_x = style_config.get("ax_cfg", {}).get("xscale", "linear") == "log"
    annotate_kwargs = {
        "xycoords": "data",
        "color": "black",
        "fontsize": 20,
        "horizontalalignment": "left",
        "verticalalignment": "top",
    }
    annotate_kwargs.update(style_config.get("annotate_cfg", {}))

    # add aux binning labels to the top right of each plot
    aux_label_prefix = style_config.get("aux_label_prefix", "Ancillary region {}:")
    if aux_labels is None:
        aux_labels = y_variable_inst.x_labels
    if aux_labels:
        if len(aux_labels) == len(axes):
            for i, aux_label in enumerate(aux_labels):
                label = aux_label
                if aux_label_prefix:
                    label = aux_label_prefix.format(i + 1) + "\n " + aux_label
                this_annotation = annotate_kwargs.copy()
                this_annotation["text"] = label
                this_annotation["xy"] = (
                    get_position(*axes[i].get_xlim(), factor=0.05, logscale=log_x),
                    get_position(*axes[i].get_ylim(), factor=0.95, logscale=log_y),
                )
                axes[i].annotate(**this_annotation)
    # cms label
    if cms_label != "skip":
        cms_label_kwargs = get_cms_label(axes[0], cms_label)
        cms_label_kwargs.update(style_config.get("cms_label_cfg", {}))

        # one label on left; get_cms_label sets exp="" for labels that contain "CMS" themselves (e.g. "pw")
        left_label_kwargs = {"exp": cms_label_kwargs["exp"]} if "exp" in cms_label_kwargs else {}
        mplhep.cms.label(ax=axes[0], llabel=cms_label_kwargs["llabel"],
                         data=cms_label_kwargs["data"], rlabel="", **left_label_kwargs)

        # one label on right
        mplhep.cms.label(ax=axes[-1], llabel="", label="", exp="",
                         lumi=cms_label_kwargs["lumi"],
                         com=cms_label_kwargs["com"])

    plt.tight_layout()

    return fig, x


def plot_shifted_variable_unrolled(
    hists: OrderedDict,
    config_inst: od.Config,
    category_inst: od.Category,
    variable_insts: list[od.Variable],
    shift_insts: list[od.Shift] | None,
    style_config: dict | None = None,
    density: bool | None = False,
    shape_norm: bool = False,
    yscale: str | None = None,
    hide_stat_errors: bool | None = None,
    legend_title: str | None = None,
    process_settings: dict | None = None,
    variable_settings: dict | None = None,
    **kwargs,
) -> tuple[plt.Figure, tuple]:
    """
    Unrolled version of :py:func:`columnflow.plotting.plot_functions_1d.plot_shifted_variable` for a 2d variable
    (e.g. ``--variables lepton_pt-lepton_flavour``, task ``cf.PlotShiftedVariablesPerShift1D``): the sum of all
    processes for the nominal and the shifted histograms, one panel per bin of the second variable, with the ratio to
    nominal below. The legend gives the integrated rate change of each shift, the panel annotations the one per panel.
    """
    import hist

    if len(variable_insts) != 2:
        raise AssertionError(
            "columnflow.plotting.cmsGhent.unrolled.plot_shifted_variable_unrolled needs a 2d variable, "
            f"but a {len(variable_insts)}d variable has been provided",
        )
    x_variable_inst, y_variable_inst = variable_insts

    hists, process_style_config = apply_process_settings(hists, process_settings)
    hists, variable_style_config = apply_variable_settings(hists, variable_insts, variable_settings)
    if kwargs.get("remove_negative", None):
        hists = remove_negative_contributions(hists)
    hists = apply_process_scaling(hists)
    if density:
        hists = apply_density(hists, density)

    # add missing shifts to all histograms and sum over processes
    all_shifts = set.union(*[set(h.axes["shift"]) for h in hists.values()])
    for h in hists.values():
        add_missing_shifts(h, all_shifts, str_axis="shift", nominal_bin="nominal")
    h_sum = sum_hists(hists.values())

    colors = {
        "nominal": "black",
        "up": "red",
        "down": "blue",
    }
    shift_insts_sum = [config_inst.get_shift(shift_name) for shift_name in h_sum.axes["shift"]]

    # integrated rate change per shift for the legend
    def rate_change(h_shift, h_nominal) -> float:
        return h_shift.values().sum() / h_nominal.values().sum() - 1

    h_nominal_all = h_sum[{"shift": hist.loc("nominal")}]
    labels = {}
    for shift_inst in shift_insts_sum:
        label = shift_inst.label
        if not shift_inst.is_nominal:
            diff = rate_change(h_sum[{"shift": hist.loc(shift_inst.name)}], h_nominal_all)
            label += " ({0:+.2f}%)".format(diff * 100)
        labels[shift_inst.name] = label

    # one plot config per bin of the second variable
    y_name = y_variable_inst.name
    n_panels = h_sum.axes[y_name].size
    plot_configs = []
    panel_changes = []
    for i in range(n_panels):
        h_panel = h_sum[{y_name: i}]
        h_panel_nominal = h_panel[{"shift": hist.loc("nominal")}]
        ratio_norm = h_panel_nominal.values()

        plot_config = OrderedDict()
        changes = []
        for shift_inst in shift_insts_sum:
            h = h_panel[{"shift": hist.loc(shift_inst.name)}]
            if not shift_inst.is_nominal:
                changes.append("{0}: {1:+.2f}%".format(
                    shift_inst.direction,
                    rate_change(h, h_panel_nominal) * 100,
                ))
            plot_config[shift_inst.name] = plot_cfg = {
                "method": "draw_hist",
                "hist": h,
                "kwargs": {
                    "norm": h.values().sum() if shape_norm else 1,
                    "label": labels[shift_inst.name],
                    "color": colors[shift_inst.direction],
                },
                "ratio_kwargs": {
                    "norm": ratio_norm,
                    "color": colors[shift_inst.direction],
                },
            }
            if hide_stat_errors:
                for key in ("kwargs", "ratio_kwargs"):
                    plot_cfg[key]["yerr"] = None
        plot_configs.append(plot_config)
        panel_changes.append(", ".join(changes))

    # panel annotations: bin label of the second variable and the rate change in that panel
    y_labels = y_variable_inst.x_labels
    if not y_labels or len(y_labels) != n_panels:
        y_labels = [f"{y_variable_inst.x_title} bin {i}" for i in range(n_panels)]
    aux_labels = [f"{y_label}\n{change}" for y_label, change in zip(y_labels, panel_changes)]

    # legend title: process label if only one process, then the category label
    if not legend_title and len(hists) == 1:
        legend_title = list(hists.keys())[0].label

    if not yscale:
        yscale = "log" if x_variable_inst.log_y else "linear"

    default_style_config = prepare_style_config(
        config_inst=config_inst,
        variable_inst=x_variable_inst,
        category_inst=category_inst,
        density=density,
        shape_norm=shape_norm,
        yscale=yscale,
    )
    default_style_config["rax_cfg"]["ylim"] = (0.25, 1.75)
    default_style_config["rax_cfg"]["ylabel"] = "Ratio"
    if shape_norm:
        default_style_config["ax_cfg"]["ylabel"] = "Normalized entries"
    style_config = law.util.merge_dicts(
        default_style_config,
        process_style_config,
        variable_style_config[x_variable_inst],
        style_config,
        deep=True,
    )
    if legend_title:
        category_text = style_config.get("annotate_cfg", {}).get("text")
        style_config.setdefault("annotate_cfg", {})["text"] = (
            f"{legend_title}\n{category_text}" if category_text else legend_title
        )

    return draw_unrolled(plot_configs, x_variable_inst, y_variable_inst, style_config, aux_labels=aux_labels, **kwargs)
