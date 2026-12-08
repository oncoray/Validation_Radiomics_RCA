"""Plotting utilities for study characteristics and reporting quality."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import spearmanr



def set_plotting_style():
    """Apply the manuscript plotting settings."""
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 6,
        "axes.titlesize": 7,
        "axes.labelsize": 6,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams["svg.fonttype"] = "none"


def plot_outcome_categories(
    ax,
    df,
    category_col="category",
    title="Evaluated outcomes",
    startangle=150
):
    plot_df = df[[category_col]].copy()

    # Rename categories for display
    label_map = {
        "response": "Response",
        "survival": "Time-to-event",
        "time-to-event": "Time-to-event",
        "lymph node metastases": "Lymph node metastases",
        "lymph node metastasis": "Lymph node metastases"
    }

    plot_df[category_col] = (
        plot_df[category_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(label_map)
    )

    # Desired order
    order = [
        "Response",
        "Time-to-event",
        "Lymph node metastases"
    ]

    counts = (
        plot_df[category_col]
        .value_counts()
        .reindex(order)
        .fillna(0)
        .astype(int)
    )

    # Remove empty categories
    counts = counts[counts > 0]

    # Labels shown initially by ax.pie()
    labels = [
        f"{label}\n(n={count})"
        for label, count in zip(counts.index, counts.values)
    ]

    color_map = {
        "Response": "#4C78A8",
        "Time-to-event": "#F58518",
        "Lymph node metastases": "#54A24B"
    }

    colors = [
        color_map[category]
        for category in counts.index
    ]

    radius = 1.2

    wedges, texts = ax.pie(
        counts.values,
        labels=labels,
        colors=colors,
        radius=radius,
        startangle=startangle,
        counterclock=False,
        labeldistance=0.55,
        wedgeprops=dict(
            edgecolor="white",
            linewidth=0.7
        )
    )

    # Manual positions for the two large categories
    distances = {
        "Response": 0.55,
        "Time-to-event": 0.85
    }

    # Optional angular adjustment in radians
    angle_offsets = {
        "Response": 0.0,
        "Time-to-event": 0.0
    }

    for wedge, text, category in zip(
        wedges,
        texts,
        counts.index
    ):

        # LNM is too small for an internal label
        if category == "Lymph node metastases":
            text.set_visible(False)
            continue

        angle = np.deg2rad(
            (wedge.theta1 + wedge.theta2) / 2
        )

        angle += angle_offsets[category]

        dist = distances[category]

        x = dist * np.cos(angle)
        y = dist * np.sin(angle)

        text.set_position((x, y))
        text.set_ha("center")
        text.set_va("center")

    # Small legend only for LNM
    if "Lymph node metastases" in counts.index:

        lnm_handle = Patch(
            facecolor=color_map["Lymph node metastases"],
            edgecolor="none"
        )

        ax.legend(
            handles=[lnm_handle],
            labels=[
                f"Lymph node metastases "
                f"(n={counts['Lymph node metastases']})"
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.03),
            frameon=False,
            handlelength=1.0,
            handletextpad=0.5,
            borderaxespad=0.0
        )

    ax.set_title(
        title,
        fontsize=7
    )

    ax.set_aspect("equal")


def plot_validation_strategy(
    ax,
    df,
    method_col="test_method",
    title="Validation strategy"
):
    plot_df = df[[method_col]].copy()

    # Rename categories
    label_map = {
        "internal": "Internal",
        "external": "External",
        "none": "No test cohort"
    }

    plot_df[method_col] = (
        plot_df[method_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(label_map)
    )

    # Desired order
    order = [
        "External",
        "Internal",
        "No test cohort"
    ]

    counts = (
        plot_df[method_col]
        .value_counts()
        .reindex(order)
        .fillna(0)
        .astype(int)
    )

    # Remove categories with n=0
    counts = counts[counts > 0]

    labels = [
        f"{label}\n(n={count})"
        for label, count in zip(counts.index, counts.values)
    ]

    colors = [
        "#4C78A8",
        "#F58518",
        "#B8B8B8"
    ][:len(counts)]

    wedges, texts = ax.pie(
        counts.values,
        labels=labels,
        colors=colors,
        radius=1.2,
        startangle=90,
        counterclock=False,
        labeldistance=0.55,
        wedgeprops=dict(
            edgecolor="white",
            linewidth=0.7
        )
    )

    distances = [0.6, 0.5, 0.4]
    angle_offsets = [0.4, -0.5, -0.5]
    for wedge, text, dist, angle_offset in zip(wedges, texts, distances, angle_offsets):
        angle = angle_offset + np.deg2rad((wedge.theta1 + wedge.theta2) / 2)

        x = dist * np.cos(angle)
        y = dist * np.sin(angle)

        text.set_position((x, y))

    ax.set_title(
        title,
        fontsize=7
    )

    ax.set_aspect("equal")


def plot_publication_year(
    ax,
    df,
    year_col="year",
    title="Publication year",
    start_year=2015,
    end_year=2025,
    xtick_step=2,
    ytick_step=5,
    color="#4C78A8"
):
    # Count studies per year
    years = np.arange(start_year, end_year + 1)

    counts = (
        df[year_col]
        .dropna()
        .astype(int)
        .value_counts()
        .reindex(years, fill_value=0)
    )

    ax.bar(
        years,
        counts.values,
        width=1.0,
        color=color,
        alpha=0.75,
        edgecolor=color,
        linewidth=0.7
    )

    # Exactly one position for every year
    ax.set_xlim(start_year - 0.5, end_year + 0.5)

    # Which year labels are actually displayed
    ax.set_xticks(
        np.arange(start_year, end_year + 1, xtick_step)
    )

    # Y-axis spacing
    ymax = ax.get_ylim()[1]
    ax.set_yticks(
        np.arange(0, ymax + ytick_step, ytick_step)
    )

    ax.set_xlabel("Publication year")
    ax.set_ylabel("Number of studies")

    ax.set_title(
        title,
        fontsize=7
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_histogram(
    ax,
    df,
    column,
    bins=10,
    hist_range=None,
    title=None,
    xlabel=None,
    color="#4C78A8",
    xtick_step=None,
    ytick_step=None
):
    values = df[column].dropna()

    ax.hist(
        values,
        bins=bins,
        range=hist_range,
        color=color,
        alpha=0.75,
        edgecolor=color,
        linewidth=0.7
    )

    ax.set_ylabel("Number of studies")

    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if title is not None:
        ax.set_title(
            title,
            fontsize=7
        )

    # Define x-axis tick spacing
    if xtick_step is not None:
        xmin, xmax = ax.get_xlim()
        ax.set_xticks(
            np.arange(
                np.ceil(xmin / xtick_step) * xtick_step,
                xmax + xtick_step,
                xtick_step
            )
        )

    # Define y-axis tick spacing
    if ytick_step is not None:
        ymin, ymax = ax.get_ylim()
        ax.set_yticks(
            np.arange(
                0,
                ymax + ytick_step,
                ytick_step
            )
        )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def METRICS_time(ax, df):

    df = df.copy()
    df["year"] = df["year"].astype(int)

    df_metrics = (
        df
        .drop_duplicates(subset=["study", "METRICS"])
        .copy()
    )

    # ------------------------------------------------------------
    # Define year groups
    # ------------------------------------------------------------

    year_groups = [
        (2015, 2019),
        (2020, 2021),
        (2022, 2023),
        (2024, 2025)
    ]

    # ------------------------------------------------------------
    # Create group labels
    # ------------------------------------------------------------

    def make_group_label(start, end):
        if start == end:
            return str(start)[-2:]

        return f"{str(start)[-2:]}–{str(end)[-2:]}"

    group_labels = [
        make_group_label(start, end)
        for start, end in year_groups
    ]

    def assign_year_group(year):

        matching_groups = [
            make_group_label(start, end)
            for start, end in year_groups
            if start <= year <= end
        ]

        if len(matching_groups) == 0:
            return np.nan

        return matching_groups[0]

    df_plot = df_metrics.copy()

    df_plot["year_group"] = (
        df_plot["year"]
        .apply(assign_year_group)
    )

    df_plot = df_plot.dropna(
        subset=["year_group", "METRICS"]
    )

    # Numeric positions for grouped years
    group_to_x = {
        label: i
        for i, label in enumerate(group_labels)
    }

    df_plot["x_group"] = (
        df_plot["year_group"]
        .map(group_to_x)
    )

    # ------------------------------------------------------------
    # Boxplots
    # ------------------------------------------------------------

    sns.boxplot(
        data=df_plot,
        x="year_group",
        y="METRICS",
        order=group_labels,
        ax=ax,
        color="#9EC1E6",
        showfliers=False,
        width=0.45,
        boxprops={
            "alpha": 0.65,
            "zorder": 3
        },
        whiskerprops={
            "linewidth": 0.7,
            "zorder": 3
        },
        capprops={
            "linewidth": 0.7,
            "zorder": 3
        },
        medianprops={
            "color": "black",
            "linewidth": 0.8,
            "zorder": 4
        }
    )

    # ------------------------------------------------------------
    # Individual studies
    # ------------------------------------------------------------

    rng = np.random.default_rng(42)

    ax.scatter(
        df_plot["x_group"]
        + rng.uniform(
            -0.13,
            0.13,
            size=len(df_plot)
        ),
        df_plot["METRICS"],
        s=14,
        alpha=0.75,
        color="#4C78A8",
        edgecolors="black",
        linewidths=0.25,
        zorder=2
    )

    # ------------------------------------------------------------
    # Trend line
    # ------------------------------------------------------------

    sns.regplot(
        x=df_plot["x_group"],
        y=df_plot["METRICS"],
        scatter=False,
        ci=None,
        ax=ax,
        line_kws={
            "color": "#F58518",
            "linewidth": 1.2,
            "zorder": 4
        }
    )

    # ------------------------------------------------------------
    # Axes
    # ------------------------------------------------------------

    ax.set_xlabel(
        "Publication year",
        
    )

    ax.set_ylabel(
        "METRICS score (%)",
        
    )

    ax.set_xticks(
        np.arange(len(group_labels))
    )

    ax.set_xticklabels(
        group_labels,
        
    )

    ax.tick_params(
        axis="both",
        width=0.6,
        length=2.5
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5,
        zorder=0
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)

    # ------------------------------------------------------------
    # Spearman rank correlation
    # Use original publication year, not grouped positions
    # ------------------------------------------------------------

    rho_year, pval_year = spearmanr(
        df_plot["year"],
        df_plot["METRICS"]
    )

    if pval_year < 0.001:
        p_text = "<0.001"
    else:
        p_text = f"{pval_year:.2f}"

    stats_text = (
        "Spearman rank test:\n"
        rf"$\rho$ = {rho_year:.2f}, P = {p_text}"
    )

    ax.text(
        0.03,
        1.02,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.3",
            edgecolor="0.4",
            facecolor="white",
            linewidth=0.6,
            alpha=0.9
        ),
        zorder=10
    )


def plot_study_characteristics(study_data, outcome, save=False, output_dir="."):
    """Create the manuscript figure; optionally save it to output_dir."""
    from pathlib import Path
    output_dir = Path(output_dir)
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)

    def mm_to_inch(mm):
        return mm / 25.4

    fig, axes = plt.subplots(
        2, 2,
        figsize=(mm_to_inch(90), mm_to_inch(85)),
        gridspec_kw={'width_ratios': [1, 1.3]}
    )

    plot_outcome_categories(axes[0, 1], outcome, category_col="category", title="Evaluated outcomes")
    plot_validation_strategy(axes[1, 1], study_data, method_col="test_method", title="Validation strategy")
    plot_publication_year(
        axes[0, 0],
        study_data,
        year_col="year",
        title="Publication year",
        start_year=2015,
        end_year=2025,
        xtick_step=2,
        ytick_step=5,
    )

    plot_histogram(
        axes[1, 0],
        study_data,
        column="training_size",
        bins=11,
        hist_range=(0, 405),
        title="Training set size",
        xlabel="Training set size",
        xtick_step=100,
        ytick_step=5
    )

    plt.tight_layout()
    if save:
        fig.savefig(output_dir / "data_analysis.svg", bbox_inches='tight')
    return fig


def plot_metrics_over_time(study_data, save=False, output_dir="."):
    """Create the manuscript figure; optionally save it to output_dir."""
    from pathlib import Path
    output_dir = Path(output_dir)
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)

    def mm_to_inch(mm):
        return mm / 25.4

    fig, axes = plt.subplots(
        1, 1,
        figsize=(mm_to_inch(120), mm_to_inch(70)),
    )

    METRICS_time(axes, study_data)

    plt.tight_layout()
    if save:
        fig.savefig(output_dir / "METRICS.png", dpi=600, bbox_inches='tight')
    return fig


# Validation results and study-level association plots
import pandas as pd
from matplotlib.colors import to_rgba
from scipy.stats import kruskal, mannwhitneyu


def shorten_year(year):
    return str(int(year))[-2:]


def plot_multiple_comparisons(
    ax,
    df,
    comp_column="result",
    invert_yaxis=False,
    y_label="AUC / C-index",
    title=None
):
    y_min = df[comp_column].min()
    y_max = df[comp_column].max()
    df_plot = df.dropna(subset=[comp_column]).copy()

    # ------------------------------------------------------------
    # Categories
    # ------------------------------------------------------------

    df_plot["test_method"] = (
        df_plot["test_method"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    order = [
        c for c in ["external", "internal", "none"]
        if c in df_plot["test_method"].unique()
    ]

    display_labels = {
        "external": "External",
        "internal": "Internal",
        "none": "No cohort"
    }

    box_palette = {
        "external": "#D6EAF8",
        "internal": "#FAD7A0",
        "none": "#E0E0E0"
    }

    dot_palette = {
        "external": "tab:blue",
        "internal": "tab:orange",
        "none": "tab:gray"
    }

    box_width = 0.4

    # ------------------------------------------------------------
    # Statistical test
    # ------------------------------------------------------------

    grouped_values = [
        df_plot.loc[
            df_plot["test_method"] == group,
            comp_column
        ].dropna().values
        for group in order
    ]

    _, pval = kruskal(*grouped_values)

    # ------------------------------------------------------------
    # Manual jitter
    # ------------------------------------------------------------

    group_to_x = {
        group: i
        for i, group in enumerate(order)
    }

    rng = np.random.default_rng(100)
    scatter_width = (box_width - 0.05) / 2

    df_plot["x_base"] = df_plot["test_method"].map(group_to_x)

    df_plot["x_jittered"] = (
        df_plot["x_base"]
        + rng.uniform(
            -scatter_width,
            scatter_width,
            size=len(df_plot)
        )
    )

    # ============================================================
    # 1) Dots first
    # ============================================================

    for group in order:

        mask = df_plot["test_method"] == group

        face_color = to_rgba(
            dot_palette[group],
            alpha=0.65
        )

        ax.scatter(
            df_plot.loc[mask, "x_jittered"],
            df_plot.loc[mask, comp_column],
            s=14,
            marker="o",
            facecolors=face_color,
            edgecolors=dot_palette[group],
            linewidths=0.7,
            zorder=1
        )

    # ============================================================
    # 2) Boxplots in front
    # ============================================================

    sns.boxplot(
        data=df_plot,
        x="test_method",
        y=comp_column,
        order=order,
        hue="test_method",
        hue_order=order,
        legend=False,
        dodge=False,
        palette=box_palette,
        width=box_width,
        showfliers=False,
        linewidth=0.7,
        ax=ax,
        boxprops={
            "alpha": 0.45,
            "zorder": 3
        },
        whiskerprops={
            "alpha": 0.9,
            "zorder": 4
        },
        capprops={
            "alpha": 0.9,
            "zorder": 4
        },
        medianprops={
            "color": "black",
            "linewidth": 0.8,
            "zorder": 5
        }
    )

    # ------------------------------------------------------------
    # X labels including n
    # ------------------------------------------------------------

    x_labels = []

    for group in order:

        n = df_plot.loc[
            df_plot["test_method"] == group,
            comp_column
        ].notna().sum()

        x_labels.append(
            f"{display_labels[group]}\n(n={n})"
        )

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(x_labels)

    # ------------------------------------------------------------
    # Statistical annotation
    # ------------------------------------------------------------
    if pval < 0.01:
        sig_sign = "**"
    elif pval < 0.05:
        sig_sign = "*"
    else:
        sig_sign = ""


    if pval < 0.01:
        p_text = " P ≤ 0.01" + sig_sign
    else:
        p_text = f"P = {pval:.2f}" + sig_sign

    #stats_text = f"Kruskal–Wallis test: {p_text}"
    stats_text = f"{p_text}"
    ax.text(
        0.06,
        0.92,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            edgecolor="0.4",
            facecolor="white",
            linewidth=0.6
        ),
        clip_on=False,
        zorder=10
    )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------

    ax.set_xlabel("")
    ax.set_ylabel(y_label)
    ax.set_ylim(y_min - 0.05, y_max + 0.08)
    if title is not None:
        ax.set_title(title)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        width=0.6,
        length=2.5
    )

    if invert_yaxis:
        ax.invert_yaxis()


def plot_model_comparisons(
    ax,
    df,
    comp_column="result",
    invert_yaxis=False,
    y_label="AUC / C-index",
    title=None
):

    y_min = df[comp_column].min()
    y_max = df[comp_column].max()

    df_plot = df.dropna(
        subset=[comp_column]
    ).copy()

    # ------------------------------------------------------------
    # Model categories
    # ------------------------------------------------------------

    linear_models = [
        "LogisticRegression",
        "CoxRegression",
        "SingleFeature",
        "IdenticalModel"
    ]

    df_plot["model_cat"] = "Other"

    df_plot.loc[
        df_plot["model_type"].isin(linear_models),
        "model_cat"
    ] = "Regression"

    order = [
        group
        for group in ["Regression", "Other"]
        if group in df_plot["model_cat"].unique()
    ]

    box_palette = {
        "Regression": "#D6EAF8",
        "Other": "#FAD7A0"
    }

    dot_palette = {
        "Regression": "tab:blue",
        "Other": "tab:orange"
    }

    box_width = 0.4

    # ------------------------------------------------------------
    # Mann–Whitney U
    # ------------------------------------------------------------

    grouped_values = [
        df_plot.loc[
            df_plot["model_cat"] == group,
            comp_column
        ].dropna().values
        for group in order
    ]

    pval = np.nan

    if (
        len(grouped_values) == 2
        and np.all([
            len(group) > 0
            for group in grouped_values
        ])
    ):
        _, pval = mannwhitneyu(
            grouped_values[0],
            grouped_values[1],
            alternative="two-sided"
        )

    # ------------------------------------------------------------
    # Manual jitter
    # ------------------------------------------------------------

    group_to_x = {
        group: i
        for i, group in enumerate(order)
    }

    rng = np.random.default_rng(100)
    scatter_width = (box_width - 0.05) / 2

    df_plot["x_base"] = (
        df_plot["model_cat"]
        .map(group_to_x)
    )

    df_plot["x_jittered"] = (
        df_plot["x_base"]
        + rng.uniform(
            -scatter_width,
            scatter_width,
            size=len(df_plot)
        )
    )

    # ============================================================
    # 1) Dots first
    # ============================================================

    for group in order:

        mask = df_plot["model_cat"] == group

        face_color = to_rgba(
            dot_palette[group],
            alpha=0.65
        )

        ax.scatter(
            df_plot.loc[mask, "x_jittered"],
            df_plot.loc[mask, comp_column],
            s=14,
            marker="o",
            facecolors=face_color,
            edgecolors=dot_palette[group],
            linewidths=0.7,
            zorder=1
        )

    # ============================================================
    # 2) Boxplots in front
    # ============================================================

    sns.boxplot(
        data=df_plot,
        x="model_cat",
        y=comp_column,
        order=order,
        hue="model_cat",
        hue_order=order,
        legend=False,
        dodge=False,
        palette=box_palette,
        width=box_width,
        showfliers=False,
        linewidth=0.7,
        ax=ax,
        boxprops={
            "alpha": 0.45,
            "zorder": 3
        },
        whiskerprops={
            "alpha": 0.9,
            "zorder": 4
        },
        capprops={
            "alpha": 0.9,
            "zorder": 4
        },
        medianprops={
            "color": "black",
            "linewidth": 0.8,
            "zorder": 5
        }
    )

    # ------------------------------------------------------------
    # X labels including n
    # ------------------------------------------------------------

    x_labels = []

    for group in order:

        n = df_plot.loc[
            df_plot["model_cat"] == group,
            comp_column
        ].notna().sum()

        display_group = (
            "Regression"
            if group == "Regression"
            else group
        )

        x_labels.append(
            f"{display_group}\n(n={n})"
        )

    ax.set_xticks(
        np.arange(len(order))
    )

    ax.set_xticklabels(
        x_labels
    )

    # ------------------------------------------------------------
    # Mann–Whitney annotation
    # ------------------------------------------------------------

    if not np.isnan(pval):

        if pval < 0.01:
            sig_sign = "**"
        elif pval < 0.05:
            sig_sign = "*"
        else:
            sig_sign = ""

        if pval < 0.01:
            p_text = " P ≤ 0.01"
        else:
            p_text = f"P = {pval:.2f}"
        #stats_text = f"Mann–Whitney U test: {p_text}" + sig_sign
        stats_text = f"{p_text}" + sig_sign
        ax.text(
            0.06,
            0.92,
            stats_text,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.25",
                edgecolor="0.4",
                facecolor="white",
                linewidth=0.6
            ),
            clip_on=False,
            zorder=10
        )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------

    ax.set_xlabel("")
    ax.set_ylabel(y_label, fontsize=7)
    ax.set_ylim(y_min-0.05, y_max+0.08)
    if title is not None:
        ax.set_title(title)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        width=0.6,
        length=2.5
    )
    ax.set_xlim(-0.4, 1.4)

    if invert_yaxis:
        ax.invert_yaxis()


def trend_boxplot(
    ax,
    df,
    groups,
    comp_column="result",
    x_axis="training_size",
    x_label=None,
    y_label="AUC / C-index",
    box_color="#D6EAF8",
    dot_color="tab:blue",
    title=None
):
    df_plot = df.dropna(
        subset=[comp_column, x_axis]
    ).copy()

    y_min = df_plot[comp_column].min()
    y_max = df_plot[comp_column].max()

    box_width = 0.4

    # box_color = "#D6EAF8"
    # dot_color = "tab:blue"
    trend_color = "tab:grey"

    # ------------------------------------------------------------
    # Groups
    # ------------------------------------------------------------

    def make_group_label(start, end):
        if x_axis == "year":
            if start == end:
                return shorten_year(start)
            return f"{shorten_year(start)}–{shorten_year(end)}"


        if x_axis == "training_size":
            if start == groups[0][0]:
                return f"≤{end}"
            elif end == groups[-1][1]:
                return f">{start - 1}"
            else:
                return f"{start}–{end}"


        if start == end:
            return str(start)

        return f"{start}–{end}"

    group_labels = [
        make_group_label(start, end)
        for start, end in groups
    ]

    def assign_group(value):

        if pd.isna(value):
            return np.nan

        for start, end in groups:
            if start <= value <= end:
                return make_group_label(start, end)

        return np.nan

    df_plot["plot_group"] = (
        df_plot[x_axis]
        .apply(assign_group)
    )

    df_plot = df_plot.dropna(
        subset=["plot_group"]
    )

    group_to_x = {
        group: i
        for i, group in enumerate(group_labels)
    }

    df_plot["x_group"] = (
        df_plot["plot_group"]
        .map(group_to_x)
    )

    # ------------------------------------------------------------
    # Manual jitter
    # ------------------------------------------------------------

    rng = np.random.default_rng(100)
    scatter_width = (box_width - 0.05) / 2

    df_plot["x_jittered"] = (
        df_plot["x_group"]
        + rng.uniform(
            -scatter_width,
            scatter_width,
            size=len(df_plot)
        )
    )

    # ============================================================
    # 1) Dots first
    # ============================================================

    face_color = to_rgba(
        dot_color,
        alpha=0.65
    )

    ax.scatter(
        df_plot["x_jittered"],
        df_plot[comp_column],
        s=14,
        marker="o",
        facecolors=face_color,
        edgecolors=dot_color,
        linewidths=0.7,
        zorder=1
    )

    # ============================================================
    # 2) Boxplots in front
    # ============================================================

    sns.boxplot(
        data=df_plot,
        x="plot_group",
        y=comp_column,
        order=group_labels,
        color=box_color,
        width=box_width,
        showfliers=False,
        linewidth=0.7,
        ax=ax,
        boxprops={
            "alpha": 0.45,
            "zorder": 3
        },
        whiskerprops={
            "alpha": 0.9,
            "zorder": 4
        },
        capprops={
            "alpha": 0.9,
            "zorder": 4
        },
        medianprops={
            "color": "black",
            "linewidth": 0.8,
            "zorder": 5
        }
    )

    # ------------------------------------------------------------
    # Trend line
    # ------------------------------------------------------------

    sns.regplot(
        x=df_plot["x_group"],
        y=df_plot[comp_column],
        scatter=False,
        ci=None,
        ax=ax,
        line_kws={
            "color": trend_color,
            "linewidth": 1.2,
            "zorder": 2
        }
    )

    # ------------------------------------------------------------
    # Spearman test on original values
    # ------------------------------------------------------------

    rho, pval = spearmanr(
        df_plot[x_axis],
        df_plot[comp_column]
    )

    if pval < 0.01:
        sig_sign = "**"
    elif pval < 0.05:
        sig_sign = "*"
    else:
        sig_sign = ""

    if pval < 0.01:
        p_text = " P ≤ 0.01"
    else:
        p_text = f"P = {pval:.2f}"
    #stats_text = rf"Spearman rank test: $\rho$ = {rho:.2f}, {p_text}" + sig_sign
    stats_text = rf"$\rho$ = {rho:.2f}, {p_text}" + sig_sign
    ax.text(
        0.06,
        0.92,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.2",
            edgecolor="0.4",
            facecolor="white",
            linewidth=0.6
        ),
        clip_on=False,
        zorder=10
    )

    # ------------------------------------------------------------
    # X labels including n
    # ------------------------------------------------------------

    x_labels = []

    for group in group_labels:

        n = df_plot.loc[
            df_plot["plot_group"] == group,
            comp_column
        ].notna().sum()

        x_labels.append(
            f"{group}\n(n={n})"
        )

    ax.set_xticks(
        np.arange(len(group_labels))
    )

    ax.set_xticklabels(
        x_labels
    )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------

    if x_label is None:
        x_label = x_axis.replace("_", " ").capitalize()

    ax.set_xlabel("")
    ax.set_ylabel(y_label)
    ax.set_ylim(y_min-0.08, y_max+0.09)
    if title is not None:
        ax.set_title(title)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        width=0.6,
        length=2.5
    )


def plot_comparison(ax, identical, retrained, text_color=None):
    if text_color is None:
        text_color = plt.rcParams["text.color"]
    published_aucs = retrained["result_study"]
    replicated_aucs = identical["result"]
    retrained_aucs = retrained["result"]


    box_width = 0.6
    #text_color = "#000000"

    # ============================================================
    # Build plotting dataframe
    # ============================================================
    df_plot = pd.DataFrame({
        "value": np.concatenate([
            published_aucs,
            replicated_aucs,
            retrained_aucs
        ]),
        "group": (
            ["Published"] * len(published_aucs) +
            ["Direct\nvalidation"] * len(replicated_aucs) +
            ["Retrained"] * len(retrained_aucs)
        ),
        "significant": np.concatenate([
            np.repeat(False, len(published_aucs)),       # no red marking for published results
            identical["lower_CI"].to_numpy() >= 0.5,
            retrained["lower_CI"].to_numpy() >= 0.5
        ])
    })

    order = ["Published", "Retrained", "Direct\nvalidation"]

    box_palette = {
        "Published": "#D5F5E3",
        "Direct\nvalidation": "#D6EAF8",
        "Retrained": "#FAD7A0"
    }

    dot_palette = {
        "Published": "tab:green",
        "Direct\nvalidation": "tab:blue",
        "Retrained": "tab:orange"
    }

    # ============================================================
    # Manual x positions for jittered dots
    # ============================================================
    group_to_x = {group: i for i, group in enumerate(order)}
    rng = np.random.default_rng(100)
    scatter_width = (box_width - 0.05) / 2

    df_plot["x_base"] = df_plot["group"].map(group_to_x)
    df_plot["x_jittered"] = (
        df_plot["x_base"] +
        rng.uniform(-scatter_width, scatter_width, size=len(df_plot))
    )

    # ============================================================
    # 1) Plot dots first: behind the boxplots
    # ============================================================
    for group, symbol in zip(order, ["o", "^", "s"]):
        mask = df_plot["group"] == group
        face_color = to_rgba(dot_palette[group], alpha=0.65)

        ax.scatter(
            df_plot.loc[mask, "x_jittered"],
            df_plot.loc[mask, "value"],
            s=21,
            marker=symbol,
            facecolors=face_color,
            edgecolors=dot_palette[group],   # same color, but fully opaque → appears darker
            linewidths=0.7,
            zorder=1,
            label=group.replace("\n", " ")
        )
    # ============================================================
    # 2) Plot boxplots second: in front, but transparent
    # ============================================================
    sns.boxplot(
        data=df_plot,
        x="group",
        y="value",
        order=order,
        hue="group",
        hue_order=order,
        legend=False,
        dodge=False,
        palette=box_palette,
        width=box_width,
        showfliers=False,
        linewidth=0.7,
        ax=ax,
        boxprops={"alpha": 0.45, "zorder": 3},
        whiskerprops={"alpha": 0.9, "zorder": 4},
        capprops={"alpha": 0.9, "zorder": 4},
        medianprops={"color": "black", "linewidth": 0.8, "zorder": 5}
    )

    # Ensure box faces are transparent and in front of dots
    for patch in ax.patches:
        patch.set_alpha(0.45)
        patch.set_zorder(3)

    # ============================================================
    # 3) Plot red outlines last: above dots and boxplots
    # ============================================================
    mask_sig = df_plot["significant"]

    ax.scatter(
        df_plot.loc[mask_sig, "x_jittered"],
        df_plot.loc[mask_sig, "value"],
        marker="s",
        facecolors="none",
        edgecolors="red",
        s=24,
        linewidth=0.7,
        zorder=6,
  
    )
    # chance-level reference line
    ax.axhline(0.5, linestyle="--", linewidth=0.7, color="0.1")
    # ============================================================
    # Formatting
    # ============================================================
    #ax.set_title("Validation Results", fontsize=AXIS_LABEL_SIZE, color=text_color)
    ax.set_xlabel("")
    ax.set_ylabel("AUC / C-index", color=text_color)
    x_labels = []
    for group in order:
        # get current group and remove nans
        group_values = df_plot.loc[df_plot["group"] == group, "value"].dropna()
        n = len(group_values)
        x_labels.append(f"{group}\n(n={n})")


        
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(x_labels)

    ax.set_ylim(0.35, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis="x")
    ax.tick_params(axis="y")


def plot_connection(ax, identical, retrained, text_color=None, sort_by="published", ascending=True):
    if text_color is None:
        text_color = plt.rcParams["text.color"]
    # ============================================================
    # 1) adapt column names
    # ============================================================
    STUDY_COL = "study"
    MODEL_COL = "model"
    ENDPOINT_COL = "endpoint"

    PUBLISHED_COL = "result_study"   # in retrained
    RETRAINED_COL = "result"         # in retrained
    IDENTICAL_COL = "result"         # in identical

    identical['significant'] = identical["lower_CI"] >= 0.5
    retrained['significant'] = retrained["lower_CI"] >= 0.5

    #text_color = "#000000"
    # ============================================================
    # 2) build plotting table
    #    retraining table is the reference table (46 rows)
    # ============================================================
    plot_df = retrained[
        [STUDY_COL, MODEL_COL, ENDPOINT_COL,PUBLISHED_COL, RETRAINED_COL, "significant"]
    ].copy()

    plot_df = plot_df.rename(columns={
        PUBLISHED_COL: "published",
        RETRAINED_COL: "retrained",
        "significant": "retrained_significant"
    })

    # lookup table from identical replication
    identical_lookup = identical[
        [STUDY_COL, MODEL_COL, IDENTICAL_COL, "significant"]
    ].copy()

    identical_lookup = identical_lookup.rename(columns={
        IDENTICAL_COL: "identical",
        "significant": "identical_significant"
    })

    # merge identical replication into retraining table
    plot_df = plot_df.merge(
        identical_lookup,
        on=[STUDY_COL, MODEL_COL],
        how="left"
    )

    plot_df["identical_significant"] = plot_df["identical_significant"].fillna(False).astype(bool)




    # ============================================================
    # 3) sort options
    # ============================================================

    # Additional useful sorting columns
    plot_df["diff_retrained"] = plot_df["published"] - plot_df["retrained"]
    plot_df["diff_identical"] = plot_df["published"] - plot_df["identical"]
    plot_df["best_validation"] = plot_df[["retrained", "identical"]].max(axis=1)
    plot_df["has_identical"] = plot_df["identical"].notna()

    # Choose sorting variable here
    SORT_BY = sort_by

    # Options:
    # "retrained"       -> sort by retraining performance
    # "identical"       -> sort by identical replication performance
    # "published"       -> sort by originally reported performance
    # "diff_retrained"  -> sort by published - retrained
    # "diff_identical"  -> sort by published - identical
    # "best_validation" -> sort by best available validation result
    # "study"           -> sort alphabetically by study
    # "endpoint"        -> sort alphabetically by endpoint
    # "has_identical"   -> group models with identical replication

    ASCENDING = ascending

    plot_df = plot_df.sort_values(
        SORT_BY,
        ascending=ASCENDING,
        na_position="last"
    ).reset_index(drop=True)

    # short reference labels after sorting
    plot_df["ref_id"] = np.arange(1, len(plot_df) + 1)
    plot_df["label"] = "[" + plot_df["ref_id"].astype(str) + "]"

    # ============================================================
    # 4) plot: horizontal layout with models on x-axis
    # ============================================================
    x_positions = np.arange(len(plot_df))

    # fig, ax = plt.subplots(figsize=(8, 4))

    # fixed colors
    published_color = "tab:green"
    retrained_color = "tab:orange"
    identical_color = "tab:blue"

    retrained_line_color = "0.65"
    identical_line_color = "0.35"

    for i, row in plot_df.iterrows():
        x = x_positions[i]

        # vertical line from published to retrained
        if pd.notna(row["published"]) and pd.notna(row["retrained"]):
            ax.plot(
                [x, x],
                [row["published"], row["retrained"]],
                color=retrained_line_color,
                linewidth=0.7,
                alpha=0.8,
                zorder=1
            )

        # vertical line from published to identical replication
        if pd.notna(row["published"]) and pd.notna(row["identical"]):
            ax.plot(
                [x, x],
                [row["published"], row["identical"]],
                color=identical_line_color,
                linewidth=0.7,
                linestyle="--",
                alpha=0.8,
                zorder=1
            )


    face_color_pub = to_rgba(published_color, alpha=0.75)

    ax.scatter(
        x_positions,
        plot_df["published"],
        marker="o",
        s=21,
        facecolors=face_color_pub,
        edgecolors=published_color,   # same color, but fully opaque → appears darker
        linewidths=0.7,
        zorder=3,
        label="Published"
    )

    face_color_re = to_rgba(retrained_color, alpha=0.75)

    ax.scatter(
        x_positions,
        plot_df["retrained"],
        marker="^",
        s=21,
        facecolors=face_color_re,
        edgecolors=retrained_color,   # same color, but fully opaque → appears darker
        linewidths=0.7,
        zorder=3,
        label="Retrained"
    )

    mask_identical = plot_df["identical"].notna()
    face_color_id = to_rgba(identical_color, alpha=0.75)
    ax.scatter(
        x_positions[mask_identical],
        plot_df.loc[mask_identical, "identical"],
        marker="s",
        s=21,
        facecolors=face_color_id,
        edgecolors=identical_color,
        linewidths=0.7,
        label="Direct validation",
        zorder=3
    )

    mask_sig = plot_df["retrained_significant"].astype("boolean")

    ax.scatter(
        x_positions[mask_sig],
        plot_df.loc[mask_sig, "retrained"],
        marker="^",
        facecolors="none",
        edgecolors="red",
        s=21,
        linewidth=0.7,
        zorder=6,
  
    )
    
    mask_sig_id = plot_df["identical_significant"].astype("boolean")
    ax.scatter(
        x_positions[mask_sig_id],
        plot_df.loc[mask_sig_id, "identical"],
        marker="s",
        facecolors="none",
        edgecolors="red",
        s=21,
        linewidth=0.7,
        zorder=6,
        label = "95% CI > 0.5"
    )

    # chance-level reference line
    ax.axhline(0.5, linestyle="--", linewidth=0.7, color="0.1")

    # formatting
    ax.set_ylabel("AUC / C-index")
    ax.set_xlabel("Validated models")
    #ax.set_title("Published and independently validated model performance")
    ax.set_xlim(x_positions[0] - 1, x_positions[-1] + 1)
    ax.set_ylim(0.35, 1)
    ax.set_xticks(x_positions)
    ax.set_xticklabels("")
    ax.set_xticks([])
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    ax.tick_params(axis="x", colors=text_color,)
    ax.tick_params(axis="y", colors=text_color, )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.35, 0.82))

    # for text in legend.get_texts():
    #     text.set_color(text_color)

    return plot_df  # Return the DataFrame for further analysis if needed


def plot_best_models(
    ax,
    final,
    retrained,
    identical,
    performance_threshold=0.60,
    ci_threshold=0.50,
    ylim=(0.35, 1.0)
):
    """
    Plot the best validated models as grouped bar plots.

    Selection:
        final["result"] >= performance_threshold
        OR
        final["lower_CI"] >= ci_threshold

    Models are matched between DataFrames using:
        ["study", "model"]

    Expected columns
    ----------------
    final:
        study
        model
        metric
        result
        lower_CI
        result_study
        lower_CI_study
        upper_CI_study

    retrained:
        study
        model
        result
        lower_CI
        upper_CI

    identical:
        study
        model
        result
        lower_CI
        upper_CI

    metric:
        "AUC" or "c_index"
    """

    # ============================================================
    # 1) Column definitions and colors
    # ============================================================
    STUDY_COL = "study"
    MODEL_COL = "model"
    METRIC_COL = "metric"

    published_color = "tab:green"
    retrained_color = "tab:orange"
    identical_color = "tab:blue"

    text_color = plt.rcParams["text.color"]

    # ============================================================
    # 2) Select best models from final
    # ============================================================
    selected = final.copy()

    selected["result"] = pd.to_numeric(
        selected["result"], errors="coerce"
    )
    selected["lower_CI"] = pd.to_numeric(
        selected["lower_CI"], errors="coerce"
    )

    selection_mask = (
        selected["result"].ge(performance_threshold).fillna(False)
        |
        selected["lower_CI"].ge(ci_threshold).fillna(False)
    )

    selected = selected.loc[selection_mask].copy()

    # Unique model = study + model
    selected = selected.drop_duplicates(
        subset=[STUDY_COL, MODEL_COL]
    )

    # ============================================================
    # 3) Start plotting table with published results
    # ============================================================
    plot_df = selected[
        [
            STUDY_COL,
            MODEL_COL,
            METRIC_COL,
            "result_study",
            "lower_CI_study",
            "upper_CI_study"
        ]
    ].copy()

    plot_df = plot_df.rename(columns={
        "result_study": "published",
        "lower_CI_study": "published_lower",
        "upper_CI_study": "published_upper"
    })

    # ============================================================
    # 4) Add retraining results
    # ============================================================
    retrained_lookup = retrained[
        [
            STUDY_COL,
            MODEL_COL,
            "result",
            "lower_CI",
            "upper_CI"
        ]
    ].copy()

    retrained_lookup = retrained_lookup.rename(columns={
        "result": "retrained",
        "lower_CI": "retrained_lower",
        "upper_CI": "retrained_upper"
    })

    plot_df = plot_df.merge(
        retrained_lookup,
        on=[STUDY_COL, MODEL_COL],
        how="left"
    )

    # ============================================================
    # 5) Add coefficient-based validation
    # ============================================================
    identical_lookup = identical[
        [
            STUDY_COL,
            MODEL_COL,
            "result",
            "lower_CI",
            "upper_CI"
        ]
    ].copy()

    identical_lookup = identical_lookup.rename(columns={
        "result": "identical",
        "lower_CI": "identical_lower",
        "upper_CI": "identical_upper"
    })

    plot_df = plot_df.merge(
        identical_lookup,
        on=[STUDY_COL, MODEL_COL],
        how="left"
    )

    # ============================================================
    # 6) Sort AUC first, C-index second
    # ============================================================
    metric_order = {
        "AUC": 0,
        "c_index": 1
    }

    plot_df["metric_order"] = plot_df[METRIC_COL].map(metric_order)

    plot_df["best_validation"] = plot_df[
        ["retrained", "identical"]
    ].max(axis=1)

    plot_df = (
        plot_df
        .sort_values(
            ["metric_order", "best_validation"],
            ascending=[True, False]
        )
        .reset_index(drop=True)
    )

    # ============================================================
    # 7) Format study labels
    #    "author_year" -> "author et al. (year)"
    # ============================================================
    def format_study_name(study):
        study = str(study)

        parts = study.rsplit("_", 2)

        # Case 1: lastname_firstletter_year
        # e.g. "Smith_J_2022"
        if (
            len(parts) == 3
            and len(parts[1]) == 1
            and parts[1].isalpha()
            and parts[2].isdigit()
        ):
            author = parts[0]
            year = parts[2]

        # Case 2: lastname_year
        # e.g. "Smith_2022"
        else:
            try:
                author, year = study.rsplit("_", 1)
            except ValueError:
                return study

        return f"{author} et al. ({year})"

    plot_df["study_label"] = plot_df[STUDY_COL].apply(
        format_study_name
    )

    # ============================================================
    # 8) Bar positions
    # ============================================================
    x = np.arange(len(plot_df))

    bar_width = 0.23

    x_published = x - bar_width
    x_retrained = x
    x_identical = x + bar_width

    pub_face = to_rgba(published_color, alpha=0.70)
    retr_face = to_rgba(retrained_color, alpha=0.70)
    id_face = to_rgba(identical_color, alpha=0.70)

    # ============================================================
    # 9) Bars
    # ============================================================
    ax.bar(
        x_published,
        plot_df["published"],
        width=bar_width,
        facecolor=pub_face,
        edgecolor=published_color,
        linewidth=0.7,
        label="Published",
        zorder=3
    )

    ax.bar(
        x_retrained,
        plot_df["retrained"],
        width=bar_width,
        facecolor=retr_face,
        edgecolor=retrained_color,
        linewidth=0.7,
        label="Signature retrained",
        zorder=3
    )

    mask_identical = plot_df["identical"].notna()

    ax.bar(
        x_identical[mask_identical],
        plot_df.loc[mask_identical, "identical"],
        width=bar_width,
        facecolor=id_face,
        edgecolor=identical_color,
        linewidth=0.7,
        label="Coefficient-based validation",
        zorder=3
    )

    # ============================================================
    # 10) Confidence intervals
    # ============================================================
    def add_errorbars(x_values, values, lower, upper):

        for xpos, value, low, high in zip(
            x_values, values, lower, upper
        ):
            if (
                pd.notna(value)
                and pd.notna(low)
                and pd.notna(high)
            ):
                lower_err = max(0, value - low)
                upper_err = max(0, high - value)

                ax.errorbar(
                    xpos,
                    value,
                    yerr=np.array([
                        [lower_err],
                        [upper_err]
                    ]),
                    fmt="none",
                    ecolor="0.15",
                    elinewidth=0.7,
                    capsize=2,
                    capthick=0.7,
                    zorder=5
                )

    # Published CIs are automatically skipped when missing
    add_errorbars(
        x_published,
        plot_df["published"],
        plot_df["published_lower"],
        plot_df["published_upper"]
    )

    add_errorbars(
        x_retrained,
        plot_df["retrained"],
        plot_df["retrained_lower"],
        plot_df["retrained_upper"]
    )

    add_errorbars(
        x_identical,
        plot_df["identical"],
        plot_df["identical_lower"],
        plot_df["identical_upper"]
    )

    # ============================================================
    # 11) Chance level
    # ============================================================
    ax.axhline(
        0.5,
        linestyle="--",
        linewidth=0.7,
        color="0.1",
        zorder=1
    )

    # ============================================================
    # 12) Separate AUC and C-index
    # ============================================================
    auc_mask = plot_df[METRIC_COL].eq("AUC")
    cindex_mask = plot_df[METRIC_COL].eq("c_index")

    n_auc = auc_mask.sum()

    if n_auc > 0 and cindex_mask.any():

        separator_x = n_auc - 0.5

        ax.axvline(
            separator_x,
            color="0.20",       # darker than before
            linewidth=1.0,
            zorder=2
        )

    # ============================================================
    # 13) Y axes
    # ============================================================
    ax.set_ylabel(
        "AUC",
        color=text_color
    )

    ax.set_ylim(*ylim)

    # Same numerical scale, different label
    ax_right = ax.secondary_yaxis("right")

    ax_right.set_ylabel(
        "C-index",
        color=text_color
    )

    ax_right.set_ylim(*ylim)

    # ============================================================
    # 14) X axis
    # ============================================================
    ax.set_xticks(x)

    ax.set_xticklabels(
        plot_df["study_label"],
        rotation=15,
        ha="center",
        color=text_color
    )

    ax.set_xlim(
        -0.6,
        len(plot_df) - 0.4
    )

    # ============================================================
    # 15) Formatting
    # ============================================================
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
        zorder=0
    )

    ax.tick_params(
        axis="x",
        colors=text_color
    )

    ax.tick_params(
        axis="y",
        colors=text_color
    )

    ax_right.tick_params(
        axis="y",
        colors=text_color
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax_right.spines["top"].set_visible(False)

    legend = ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12)
    )

    for text in legend.get_texts():
        text.set_color(text_color)

    return plot_df


# MIRP–PyRadiomics comparison
from scipy.stats import wilcoxon
from matplotlib.ticker import MultipleLocator, MaxNLocator

def plot_pyradiomics_performance(
    ax,
    df,
    title=None,
    x_col="result_mirp",
    y_col="result_pyradiomics",
    x_label="MIRP performance\n(AUC / C-index)",
    y_label="PyRadiomics performance\n(AUC / C-index)",
    dot_color="tab:blue",
    marker_size=21,
    stats_y=-0.38,
    axis_limits=None
):
    """Compare paired discrimination values and annotate Wilcoxon and Spearman tests."""
    df_plot = df.dropna(subset=[x_col, y_col]).copy()

    # ------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------
    p_wil = np.nan
    rho = np.nan
    p_corr = np.nan

    if len(df_plot) > 0:
        rho, p_corr = spearmanr(df_plot[x_col], df_plot[y_col])

    if len(df_plot) > 1:
        try:
            _, p_wil = wilcoxon(df_plot[x_col], df_plot[y_col])
        except ValueError:
            p_wil = np.nan

    def format_p(p):
        if p < 0.01:
            sig_sign = "**"
        elif p < 0.05:
            sig_sign = "*"
        else:
            sig_sign = ""


        if pd.isna(p):
            return "NA"
        elif p < 0.01:
            return "P ≤ 0.01" + sig_sign
        else:
            return f"P = {p:.2f}" + sig_sign

    p_wil_text = format_p(p_wil)
    p_corr_text = format_p(p_corr)

    # ------------------------------------------------------------
    # Limits
    # ------------------------------------------------------------
    x_min = df_plot[x_col].min()
    x_max = df_plot[x_col].max()
    y_min = df_plot[y_col].min()
    y_max = df_plot[y_col].max()

    lower = min(x_min, y_min)
    upper = max(x_max, y_max)

    pad = 0.08 * (upper - lower)
    if pad == 0:
        pad = 0.05

    limits = [lower - pad, upper + pad] if axis_limits is None else axis_limits

    # ------------------------------------------------------------
    # Scatter
    # ------------------------------------------------------------
    face_color = to_rgba(dot_color, alpha=0.65)

    ax.scatter(
        df_plot[x_col],
        df_plot[y_col],
        s=marker_size,
        marker="o",
        facecolors=face_color,
        edgecolors=dot_color,
        linewidths=0.7,
        zorder=3
    )

    # Identity line
    ax.plot(
        limits,
        limits,
        linestyle="--",
        linewidth=0.8,
        color="0.35",
        zorder=2
    )

    # ------------------------------------------------------------
    # Statistics box
    # ------------------------------------------------------------
    stats_text = (
        f"Wilcoxon signed-rank test: {p_wil_text}\n"
        rf"Spearman rank test: $\rho$ = {rho:.2f}, {p_corr_text}"
    )

    ax.text(
        0.5,
        stats_y,
        stats_text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7,
        bbox=dict(
            boxstyle="round,pad=0.3",
            edgecolor="0.4",
            facecolor="white",
            linewidth=0.6,
            alpha=0.9
        ),
        clip_on=False,
        zorder=10
    )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    if title is not None:
        n = len(df_plot)
        ax.set_title(
            f"{title} (n={n})",
            #fontsize=8
        )

    ax.tick_params(
        axis="both",
        #labelsize=7,
        width=0.6,
        length=2.5
    )

    ax.grid(
        linestyle="--",
        linewidth=0.5,
        alpha=0.5,
        zorder=0
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)

def plot_feature_correlation_histogram(
    ax,
    df,
    column,
    value_range=None,
    bins=20,
    title=None,
    xlabel=None,
    ylabel="Number of features",
    xtick_step=None,
    ytick_step=None,
    color="#4C78A8"
):
    """Plot feature-wise correlations and count values within the displayed range."""
    values = df[column].dropna()

    # Only count values actually shown
    if value_range is not None:
        values_plot = values[
            values.between(
                value_range[0],
                value_range[1],
                inclusive="both"
            )
        ]
    else:
        values_plot = values

    n = len(values_plot)

    # ------------------------------------------------------------
    # Histogram
    # ------------------------------------------------------------

    ax.hist(
        values_plot,
        bins=bins,
        range=value_range,
        color=color,
        alpha=0.65,
        edgecolor=color,
        linewidth=0.7
    )

    # ------------------------------------------------------------
    # Axes
    # ------------------------------------------------------------
    
    if value_range is not None:
        ax.set_xlim(value_range)

    ax.set_xlabel(
        xlabel if xlabel is not None else column,
        #fontsize=7
    )

    ax.set_ylabel(
        ylabel,
        #fontsize=7
    )

    if title is not None:
        ax.set_title(
            f"{title} (n={n})",
            #fontsize=8
        )

    # Tick spacing
    if xtick_step is not None:
        ax.xaxis.set_major_locator(
            MultipleLocator(xtick_step)
        )

    if ytick_step is not None:
        ax.yaxis.set_major_locator(
            MultipleLocator(ytick_step)
        )

    ax.tick_params(
        axis="both",
        #labelsize=7,
        width=0.6,
        length=2.5
    )

    # ------------------------------------------------------------
    # Style
    # ------------------------------------------------------------

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.5,
        zorder=0
    )

    ax.yaxis.set_major_locator(MaxNLocator(nbins = 4, integer=True))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)


# Clinical and feature-correlation plots
from matplotlib.colors import ListedColormap

def plot_study_correlation_heatmap(
    corr_df,
    get_study,
    ax,
    show_feature_names=False,
    show_abs_corr=False,
    correlation_threshold=0.7,
):
    """
    Correlation matrix:

    Lower triangle:
        Spearman correlation coefficients

    Upper triangle:
        Feature pairs with |rho| > correlation_threshold

    Features are grouped by study.
    """

    # ============================================================
    # Study assignment and feature sorting
    # ============================================================

    study_map = {
        feature: get_study(feature)
        for feature in corr_df.columns
    }

    sorted_features = sorted(
        corr_df.columns,
        key=lambda feature: (
            study_map[feature],
            feature
        )
    )

    corr_sorted = corr_df.loc[
        sorted_features,
        sorted_features
    ]

    studies = [
        study_map[feature]
        for feature in sorted_features
    ]

    n_features = len(corr_sorted)

    # ============================================================
    # Study boundaries and centers
    # ============================================================

    boundaries = [
        i
        for i in range(1, len(studies))
        if studies[i] != studies[i - 1]
    ]

    unique_studies = []
    study_centers = []

    start = 0

    for end in boundaries + [len(studies)]:

        unique_studies.append(
            studies[start]
        )

        study_centers.append(
            (start + end) / 2
        )

        start = end

    # ============================================================
    # Figure
    # ============================================================

    fig = ax.figure

    # ============================================================
    # Triangle masks
    # ============================================================

    upper_triangle = np.triu(
        np.ones(
            (n_features, n_features),
            dtype=bool
        ),
        k=1
    )

    # ============================================================
    # Lower triangle: correlation coefficients
    # ============================================================

    if show_abs_corr:
        corr_plot = corr_sorted.abs()
        vmin = 0
        center = None
    else:
        corr_plot = corr_sorted
        vmin = -1
        center = 0

    heatmap = sns.heatmap(
        corr_plot,
        mask=upper_triangle,
        cmap="vlag",
        vmin=vmin,
        vmax=1,
        center=center,
        square=True,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={
            "shrink": 0.75,
            "pad": 0.05,
            "label": r"Spearman $\rho$"
        },
        ax=ax
    )

    # ============================================================
    # Upper triangle: strong correlations
    # ============================================================

    high_corr = (
        corr_sorted.abs()
        > correlation_threshold
    ).astype(int)

    upper_display_mask = ~upper_triangle

    high_corr_color = "#81BD6A"

    binary_cmap = ListedColormap([
        "white",
        high_corr_color
    ])

    sns.heatmap(
        high_corr,
        mask=upper_display_mask,
        cmap=binary_cmap,
        vmin=0,
        vmax=1,
        square=True,
        cbar=False,
        xticklabels=False,
        yticklabels=False,
        ax=ax
    )

    # ============================================================
    # Study boundaries
    # ============================================================

    for position in boundaries:

        ax.axhline(
            position,
            color="black",
            linewidth=0.8,
            zorder=10
        )

        ax.axvline(
            position,
            color="black",
            linewidth=0.8,
            zorder=10
        )

    # ============================================================
    # Manual study labels
    # ============================================================

    label_map = {
        "Cusumano": "Cusumano  \net al. (2018)",
        "Dinapoli": "Dinapoli   \net al. (2018)",
        "Jiang": "Jiang      \net al. (2023)",
        "Qin": "Qin       \net al. (2024)",
        "Tang": "Tang      \net al. (2022)",
        "clinical": "Clinical"
    }

    # ============================================================
    # Labels
    # ============================================================

    if show_feature_names:

        ax.set_xticks(
            np.arange(n_features) + 0.5
        )

        ax.set_xticklabels(
            sorted_features,
            ha="center",
            va="center",
            rotation=90,
            fontsize=7,
            multialignment="center"
        )

        ax.set_yticks(
            np.arange(n_features) + 0.5
        )

        ax.set_yticklabels(
            sorted_features,
            rotation=0,
            ha="center",
            va="top",
            fontsize=7,
            multialignment="center"
        )

    else:
        formatted_labels = [
            label_map.get(study, study)
            for study in unique_studies
        ]

        ax.set_xticks(study_centers)

        ax.set_xticklabels(
            formatted_labels,
            rotation=45,
            ha="right",
            fontsize=7
        )

        ax.set_yticks(study_centers)

        ax.set_yticklabels(
            formatted_labels,
            rotation=0,
            fontsize=7
        )

    ax.tick_params(
        axis="both",
        length=0
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    # ============================================================
    # Colorbar style
    # ============================================================

    # First collection belongs to the lower-triangle heatmap
    cbar = heatmap.collections[0].colorbar

    if cbar is not None:

        cbar.ax.tick_params(
            labelsize=7,
            width=0.6,
            length=2.5
        )

        cbar.ax.set_ylabel(
            r"Spearman $\rho$",
            fontsize=7
        )

        cbar.outline.set_linewidth(0.6)

    # ============================================================
    # Legend for upper triangle
    # ============================================================

    legend_elements = [
        Patch(
            facecolor=high_corr_color,
            edgecolor="none",
            label=fr"$|\rho| > {correlation_threshold}$"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.04, 0.0),
        frameon=False,
        fontsize=7,
        handlelength=1.2,
        handleheight=1.0,
        handletextpad=0.5,
        borderaxespad=0
    )

    return fig, ax

def plot_clinical_predictor_performance(ax, df, value, low, high, title, color, ylim=(0.35, 0.75), ylabel=""):
    """Plot univariate discrimination with asymmetric confidence intervals."""
    values = df[value].to_numpy()
    lower = df[low].to_numpy()
    upper = df[high].to_numpy()
    x = np.arange(len(df))
    ax.errorbar(x, values, yerr=np.vstack([values-lower, upper-values]), fmt="o", markersize=4, capsize=3, linewidth=1.5, color=color, ecolor=color)
    ax.axhline(0.5, linestyle="--", linewidth=1, color="grey")
    labels = df['variable'].replace({'cT-stage':'cT-\nstage','cN-stage':'cN-\nstage','Tumour volume':'Tumour\nvolume'})
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_ylim(ylim)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylabel(ylabel)
    return ax


def format_clinical_pvalue(p):
    if p < 0.001:
        return r"$P < 0.001$"
    else:
        return rf"$P:{p:.1f}$"


def plot_bootstrap_comparison(
    df,
    p_values,
    ax,
    ylim=(-0.30, 0.30),
    model_labels=None
):

    # ---------------------------------------------------------
    # Columns and model labels
    # ---------------------------------------------------------
    columns = [
        "Dinapoli_2018_pCR_cT",
        "Dinapoli_2018_pCR_tumour_volume",
        "Tang_2022_pCR_cT",
        "Tang_2022_pCR_tumour_volume",
        "Qin_2024_gR_cT",
        "Qin_2024_gR_tumour_volume"
    ]

    if model_labels is None:
        model_labels = [
        "Dinapoli et al. 2018\n(pCR, AUC: 0.58)",
        "Tang et al. 2022\n(pCR, AUC: 0.64)",
        "Qin et al. 2024\n(gR, AUC: 0.60)"
    ]

    # Two positions around each model
    positions = [
        0.85, 1.15,
        1.85, 2.15,
        2.85, 3.15
    ]

    # One colour per clinical predictor
    colors = [
        "#4472C4", "#A5A5A5",
        "#4472C4", "#A5A5A5",
        "#4472C4", "#A5A5A5"
    ]

    fig = ax.figure

    # ---------------------------------------------------------
    # Plot violins
    # ---------------------------------------------------------
    for i, (column, pos, color) in enumerate(
        zip(columns, positions, colors)
    ):

        values = df[column].dropna().to_numpy()

        violin = ax.violinplot(
            values,
            positions=[pos],
            widths=0.25,
            showmeans=False,
            showmedians=False,
            showextrema=False
        )

        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.65)

        # Median and 95% bootstrap interval
        median = np.median(values)
        ci_low, ci_high = np.percentile(values, [2.5, 97.5])

        # 95% CI
        ax.plot(
            [pos, pos],
            [ci_low, ci_high],
            color="black",
            linewidth=1.5,
            zorder=3
        )

        # Median
        ax.scatter(
            pos,
            median,
            color="black",
            s=18,
            zorder=4
        )

        # P-value above violin
        ax.text(
            pos,
            ylim[1] - 0.015,
            format_clinical_pvalue(p_values[i]),
            ha="center",
            va="top",
            fontsize=9
        )

    # ---------------------------------------------------------
    # Reference line: equal performance
    # ---------------------------------------------------------
    ax.axhline(
        0,
        color="grey",
        linestyle="--",
        linewidth=1
    )

    # Direction of better performance
    ax.text(
        1.02,
        0.75,
        "Radiomics\nbetter",
        transform=ax.transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=9
    )

    ax.text(
        1.02,
        0.25,
        "Clin. predictor\nbetter",
        transform=ax.transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=9
    )


    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(model_labels)

    ax.set_ylabel(
        r"Difference in AUC ($\Delta$AUC)"
    )

    ax.set_ylim(ylim)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ---------------------------------------------------------
    # Legend
    # ---------------------------------------------------------
    legend_elements = [
        Patch(
            facecolor="#4472C4",
            alpha=0.65,
            label="cT-stage"
        ),
        Patch(
            facecolor="#A5A5A5",
            alpha=0.65,
            label="Tumour volume"
        )
    ]

    ax.legend(
        handles=legend_elements,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.5,
        handletextpad=0.5
    )



    return fig, ax


