"""Regression test for GH3556: Dodge must use the same category order in
every layer, even when a Stat has reordered the data in one layer.

A five-row frame is enough to reproduce it, and it needs no network (the
penguins dataset would have to be downloaded at test time). The crossing is
sparse: Chinstrap lives only on Dream and Gentoo only on Biscoe. In the raw
frame species first appear as Adelie, Chinstrap, Gentoo, but the Agg
groupby sorts its keys, so the aggregated Bar layer sees Adelie, Gentoo,
Chinstrap. If each layer's Dodge falls back to the order of first appearance
in its own data, the same species gets dodged into different slots in the
Bar and Dot layers and the dots float over the wrong bars.
"""

import pandas as pd
import seaborn.objects as so


def test_dodge_positions_agree_across_layers_after_agg():
    # Island/species rows: any y value works, the order is what matters.
    df = pd.DataFrame(
        {
            "island": ["Torgersen", "Biscoe", "Dream", "Dream", "Biscoe"],
            "species": ["Adelie", "Adelie", "Adelie", "Chinstrap", "Gentoo"],
            "bill_length_mm": [39.1, 39.5, 40.3, 48.7, 46.1],
        }
    )

    plotter = (
        so.Plot(df, x="island", y="bill_length_mm", color="species")
        .add(so.Bar(), so.Agg(), so.Dodge())
        .add(so.Dot(), so.Dodge())
        .plot()
    )
    ax = plotter._figure.axes[0]

    # Bar centers, keyed by facecolor
    bars = {}
    for patch in ax.patches:
        center = patch.get_x() + patch.get_width() / 2
        color = tuple(round(v, 3) for v in patch.get_facecolor()[:3])
        bars.setdefault(color, []).append(center)

    # Dot x positions, keyed by facecolor
    dots = {}
    for coll in ax.collections:
        for (x, _), fc in zip(coll.get_offsets(), coll.get_facecolor()):
            color = tuple(round(v, 3) for v in fc[:3])
            dots.setdefault(color, []).append(float(x))

    # All three species are present in both layers (guards against the
    # comparison below passing vacuously if colors collapse)
    assert len(bars) == 3

    # Every species has both bars and dots
    assert set(bars) == set(dots)

    # Every dot sits on a bar of the same color (no jitter here, so the
    # positions should match exactly up to float error)
    for color, centers in bars.items():
        for x in dots[color]:
            assert min(abs(x - c) for c in centers) < 0.01
