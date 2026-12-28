from __future__ import annotations

import matplotlib as mpl


def get_colormap(name):
    return mpl.colormaps[name]


def register_colormap(name, cmap):
    if name not in mpl.colormaps:
        mpl.colormaps.register(cmap, name=name)


def share_axis(ax0, ax1, which):
    """Handle changes to post-hoc axis sharing."""
    getattr(ax1, f"share{which}")(ax0)


def get_legend_handles(legend):
    """Handle legendHandles attribute rename."""
    return legend.legend_handles


def groupby_apply_include_groups(val):
    return {"include_groups": val}
