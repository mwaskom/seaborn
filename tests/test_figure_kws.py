import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import seaborn as sns


@pytest.fixture
def data():
    return pd.DataFrame({"x": [1, 2, 3], "y": [2, 3, 4]})


@pytest.mark.parametrize("plot", [
    lambda d, **kw: sns.FacetGrid(d, **kw),
    lambda d, **kw: sns.PairGrid(d, **kw),
    lambda d, **kw: sns.JointGrid(d, x="x", y="y", **kw),
    lambda d, **kw: sns.relplot(d, x="x", y="y", **kw),
    lambda d, **kw: sns.catplot(d, x="x", y="y", **kw),
    lambda d, **kw: sns.displot(d, x="x", **kw),
    lambda d, **kw: sns.lmplot(d, x="x", y="y", **kw),
    lambda d, **kw: sns.pairplot(d, **kw),
    lambda d, **kw: sns.jointplot(d, x="x", y="y", **kw),
])
def test_figure_options(data, plot):
    existing = plt.figure("reused")
    old_axes = existing.add_subplot()
    options = {"num": "reused", "clear": True}
    try:
        grid = plot(data, fig_kws=options)
        assert grid.figure is existing
        assert options == {"num": "reused", "clear": True}
        assert old_axes not in existing.axes
        assert existing.axes
    finally:
        plt.close(existing)


def test_figure_size_override(data):
    grid = sns.FacetGrid(data, height=3, fig_kws={"figsize": (8, 4)})
    try:
        np.testing.assert_allclose(grid.figure.get_size_inches(), [8, 4])
    finally:
        plt.close(grid.figure)


def test_conflicting_figure_options(data):
    with pytest.raises(ValueError, match="fig_kws"):
        sns.relplot(data, x="x", y="y", fig_kws={}, facet_kws={"fig_kws": {}})
    with pytest.raises(ValueError, match="fig_kws"):
        sns.pairplot(data, fig_kws={}, grid_kws={"fig_kws": {}})
