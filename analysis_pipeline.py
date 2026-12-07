
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ==========================================
# CONFIGURATION
# ==========================================

LIDAR_FOLDER = Path(
    r"C:\Users\Lenar Agustin\Documents\Flask_Mini_Project\ouster_highway_2020\highway_2020\radar_lidar_highway\lidar"
)

OUTPUT_FOLDER = Path("analysis_results")

SAMPLE_RATE = 0.01
RANDOM_SEED = 42

RANGE_LIMITS = [6559, 12623, 23888]
AMBIENT_LIMITS = [276, 404]

FIELDS = {
    "range": "range_mm",
    "intensity": "intensity",
    "reflectivity": "reflectivity",
    "ambient_light": "noise"
}


# ==========================================
# FUNCTION 1: LOAD AND FILTER DATA
# ==========================================

def load_data(folder):

    rng = np.random.default_rng(RANDOM_SEED)

    samples = {name: [] for name in FIELDS}
    scan_records = []

    scan_id = 0

    columns = list(FIELDS.values()) + ["timestamp_ns"]

    files = sorted(folder.glob("scans_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in: {folder}"
        )

    for file in files:

        print(f"Reading {file.name}...")

        parquet = pq.ParquetFile(file)

        for batch in parquet.iter_batches(
            columns=columns,
            batch_size=10
        ):

            arrays_by_field = {}

            for name, column in FIELDS.items():

                index = batch.schema.get_field_index(column)

                arrays_by_field[name] = (
                    batch.column(index).to_pylist()
                )

            timestamp_index = batch.schema.get_field_index(
                "timestamp_ns"
            )

            timestamps = batch.column(
                timestamp_index
            ).to_pylist()

            # Process each scan individually
            for row in range(batch.num_rows):

                arrays = {
                    name: np.asarray(
                        arrays_by_field[name][row],
                        dtype=np.float64
                    )
                    for name in FIELDS
                }

                # Retain only valid range measurements
                valid = arrays["range"] > 0

                # Reproducible 1% random sampling
                selected = valid & (
                    rng.random(len(valid)) < SAMPLE_RATE
                )

                for name in samples:

                    samples[name].extend(
                        arrays[name][selected]
                    )

                # Preserve actual per-scan measurements
                if np.any(valid):

                    scan_records.append({
                        "scan_id": scan_id,

                        "timestamp_ns": int(
                            timestamps[row]
                        ),

                        "valid_points": int(
                            np.sum(valid)
                        ),

                        "mean_range_m": float(
                            np.mean(
                                arrays["range"][valid]
                            ) / 1000
                        ),

                        "mean_intensity": float(
                            np.mean(
                                arrays["intensity"][valid]
                            )
                        ),

                        "mean_ambient_light": float(
                            np.mean(
                                arrays["ambient_light"][valid]
                            )
                        )
                    })

                scan_id += 1

    sampled_data = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in samples.items()
    }

    scan_summary = pd.DataFrame(scan_records)

    return sampled_data, scan_summary


# ==========================================
# FUNCTION 2: DATA QUALITY ASSESSMENT
# ==========================================

def check_data_quality(data):

    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError(
            "The analytical sample is empty."
        )

    sample_count = len(df)

    missing_by_variable = df.isna().sum()

    rows_with_missing = int(
        df.isna().any(axis=1).sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    results = []

    # Missing values per variable
    for variable in df.columns:

        missing_count = int(
            missing_by_variable[variable]
        )

        results.append({
            "Metric": "Missing Values",
            "Variable": variable,
            "Count": missing_count,
            "Percentage": (
                missing_count / sample_count
            ) * 100,
            "Handling": "Retained; no automatic removal"
        })

    # Rows containing at least one missing value
    results.append({
        "Metric": "Rows With Missing Values",
        "Variable": "All Variables",
        "Count": rows_with_missing,
        "Percentage": (
            rows_with_missing / sample_count
        ) * 100,
        "Handling": "Retained; no automatic removal"
    })

    # Completely duplicated observations
    results.append({
        "Metric": "Completely Duplicated Rows",
        "Variable": "All Four Variables",
        "Count": duplicate_rows,
        "Percentage": (
            duplicate_rows / sample_count
        ) * 100,
        "Handling": "Retained; no automatic removal"
    })

    # Total analytical sample
    results.append({
        "Metric": "Total Sampled Observations",
        "Variable": "All Variables",
        "Count": sample_count,
        "Percentage": 100.0,
        "Handling": "Analysed"
    })

    quality_report = pd.DataFrame(results)

    print("\n" + "=" * 50)
    print("DATA QUALITY ASSESSMENT")
    print("=" * 50)

    print("\nMissing Values Per Variable:")

    print(
        missing_by_variable.to_string()
    )

    print(
        f"\nRows containing missing values: "
        f"{rows_with_missing:,}"
    )

    print(
        f"Completely duplicated rows: "
        f"{duplicate_rows:,}"
    )

    print(
        f"Total sampled observations: "
        f"{sample_count:,}"
    )

    print(
        "\nNo observations were automatically "
        "removed during this assessment."
    )

    return quality_report


# ==========================================
# FUNCTION 3: DESCRIPTIVE STATISTICS
# ==========================================

def calculate_statistics(data):

    results = []

    for name, values in data.items():

        series = pd.Series(values)

        results.append({

            "Variable": name,

            "Count": series.count(),

            "Minimum": series.min(),

            "Maximum": series.max(),

            "Mean": series.mean(),

            "Variance": series.var(),

            "Standard Deviation": series.std(),

            "Median": series.median(),

            "25th Percentile": series.quantile(0.25),

            "75th Percentile": series.quantile(0.75),

            "IQR": (
                series.quantile(0.75)
                - series.quantile(0.25)
            ),

            "Skewness": series.skew()
        })

    return pd.DataFrame(results)


# ==========================================
# FUNCTION 4: CORRELATION ANALYSIS
# ==========================================

def calculate_correlations(data):

    pairs = [
        ("range", "intensity"),
        ("ambient_light", "intensity"),
        ("reflectivity", "intensity"),
        ("range", "ambient_light")
    ]

    results = []

    for first, second in pairs:

        correlation = np.corrcoef(
            data[first],
            data[second]
        )[0, 1]

        results.append({

            "Variable 1": first,

            "Variable 2": second,

            "Pearson Correlation": correlation
        })

    return pd.DataFrame(results)


# ==========================================
# FUNCTION 5: OUTLIER ASSESSMENT
# ==========================================

def assess_outliers(data):

    results = []

    for name, values in data.items():

        series = pd.Series(values)

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_fence = q1 - (1.5 * iqr)
        upper_fence = q3 + (1.5 * iqr)

        flagged = (
            (series < lower_fence)
            | (series > upper_fence)
        )

        flagged_count = int(flagged.sum())

        count = len(series)

        results.append({

            "Variable": name,

            "Count Assessed": count,

            "Q1": q1,

            "Q3": q3,

            "IQR": iqr,

            "Lower IQR Fence": lower_fence,

            "Upper IQR Fence": upper_fence,

            "Flagged Outliers": flagged_count,

            "Flagged Percentage": (
                flagged_count / count
            ) * 100,

            "Retained Observations": count,

            "Handling": "All observations retained"
        })

    return pd.DataFrame(results)


# ==========================================
# FUNCTION 6: GROUP COMPARISON
# ==========================================

def compare_groups(data):

    results = []

    range_m = data["range"] / 1000

    range_groups = [

        ("Near", range_m <= 6.559),

        ("Medium",
         (range_m > 6.559) &
         (range_m <= 12.623)),

        ("Far",
         (range_m > 12.623) &
         (range_m <= 23.888)),

        ("Very Far", range_m > 23.888)
    ]

    ambient_groups = [

        ("Low", data["ambient_light"] <= 276),

        ("Moderate",
         (data["ambient_light"] > 276) &
         (data["ambient_light"] <= 404)),

        ("High", data["ambient_light"] > 404)
    ]

    for group_name, mask in range_groups:

        values = data["intensity"][mask]

        results.append({

            "Grouping": "Range",

            "Group": group_name,

            "Count": len(values),

            "Mean Intensity": np.mean(values),

            "Standard Deviation": np.std(values)
        })

    for group_name, mask in ambient_groups:

        values = data["intensity"][mask]

        results.append({

            "Grouping": "Ambient Light",

            "Group": group_name,

            "Count": len(values),

            "Mean Intensity": np.mean(values),

            "Standard Deviation": np.std(values)
        })

    return pd.DataFrame(results)


# ==========================================
# FUNCTION 7: GENERATE STATIC GRAPHS
# ==========================================

def generate_graphs(data, groups, output_folder):

    # GRAPH 1: Range vs Intensity

    plt.figure(figsize=(9, 6))

    plt.scatter(
        data["range"] / 1000,
        data["intensity"],
        s=2,
        alpha=0.2
    )

    plt.title(
        "LiDAR Return Intensity vs Measurement Range"
    )

    plt.xlabel("Range (metres)")
    plt.ylabel("Return Intensity")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_folder / "range_intensity.png",
        dpi=150
    )

    plt.close()

    # GRAPH 2: Intensity by Range Group

    range_data = groups[
        groups["Grouping"] == "Range"
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        range_data["Group"],
        range_data["Mean Intensity"]
    )

    plt.title(
        "Mean Return Intensity by Range Group"
    )

    plt.xlabel("Range Group")
    plt.ylabel("Mean Intensity")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_folder / "range_groups.png",
        dpi=150
    )

    plt.close()

    # GRAPH 3: Intensity by Ambient-Light Group

    ambient_data = groups[
        groups["Grouping"] == "Ambient Light"
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        ambient_data["Group"],
        ambient_data["Mean Intensity"]
    )

    plt.title(
        "Mean Return Intensity by Ambient-Light Group"
    )

    plt.xlabel("Ambient-Light Group")
    plt.ylabel("Mean Intensity")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_folder / "ambient_groups.png",
        dpi=150
    )

    plt.close()


# ==========================================
# FUNCTION 8: GENERATE DATA ANIMATIONS
# ==========================================

def generate_animations(scan_summary, output_folder):

    if len(scan_summary) < 2:

        raise ValueError(
            "Not enough scans to create animations."
        )

    timeline = scan_summary.sort_values(
        "scan_id"
    ).copy()

    timeline["time_s"] = (

        timeline["timestamp_ns"]
        - timeline["timestamp_ns"].iloc[0]

    ) / 1_000_000_000

    frame_indices = np.linspace(
        1,
        len(timeline),
        min(120, len(timeline)),
        dtype=int
    )

    # ANIMATION 1: RETURN INTENSITY OVER TIME

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.set_xlim(
        timeline["time_s"].min(),
        timeline["time_s"].max()
    )

    ax.set_ylim(
        0,
        timeline["mean_intensity"].max() * 1.1
    )

    ax.set_title(
        "LiDAR Return Intensity Over Time"
    )

    ax.set_xlabel("Recording Time (seconds)")
    ax.set_ylabel("Mean Return Intensity")

    ax.grid(alpha=0.3)

    line, = ax.plot([], [], linewidth=1.5)

    current_point, = ax.plot([], [], "ro")

    def update_intensity(frame):

        current = timeline.iloc[:frame]

        x = current["time_s"]
        y = current["mean_intensity"]

        line.set_data(x, y)

        current_point.set_data(
            [x.iloc[-1]],
            [y.iloc[-1]]
        )

        ax.set_title(
            f"Return Intensity Over Time | "
            f"Scan {int(current['scan_id'].iloc[-1])}"
        )

        return line, current_point

    animation1 = FuncAnimation(
        fig,
        update_intensity,
        frames=frame_indices,
        interval=100,
        blit=False
    )

    animation1.save(
        output_folder / "intensity_over_time.gif",
        writer=PillowWriter(fps=15)
    )

    plt.close(fig)

    # ANIMATION 2: AMBIENT LIGHT VS RETURN INTENSITY

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.set_xlim(
        0,
        timeline["mean_ambient_light"].max() * 1.1
    )

    ax.set_ylim(
        0,
        timeline["mean_intensity"].max() * 1.1
    )

    ax.set_title(
        "Ambient Light vs Return Intensity"
    )

    ax.set_xlabel("Mean Ambient-Light Measurement")
    ax.set_ylabel("Mean Return Intensity")

    ax.grid(alpha=0.3)

    points = ax.scatter(
        [],
        [],
        s=15,
        alpha=0.5
    )

    current_point = ax.scatter(
        [],
        [],
        s=65,
        color="red"
    )

    def update_ambient(frame):

        current = timeline.iloc[:frame]

        x = current[
            "mean_ambient_light"
        ].to_numpy()

        y = current[
            "mean_intensity"
        ].to_numpy()

        points.set_offsets(
            np.column_stack((x, y))
        )

        current_point.set_offsets(
            np.array([[x[-1], y[-1]]])
        )

        ax.set_title(
            f"Ambient Light vs Return Intensity | "
            f"Scan {int(current['scan_id'].iloc[-1])}"
        )

        return points, current_point

    animation2 = FuncAnimation(
        fig,
        update_ambient,
        frames=frame_indices,
        interval=100,
        blit=False
    )

    animation2.save(
        output_folder / "ambient_intensity_over_time.gif",
        writer=PillowWriter(fps=15)
    )

    plt.close(fig)

    print(
        "\nBoth animations saved successfully."
    )


# ==========================================
# FUNCTION 9: SAVE RESULTS
# ==========================================

def save_results(
    statistics,
    correlations,
    groups,
    outliers,
    quality_report,
    scan_summary,
    folder
):

    statistics.to_csv(
        folder / "descriptive_statistics.csv",
        index=False
    )

    correlations.to_csv(
        folder / "correlations.csv",
        index=False
    )

    groups.to_csv(
        folder / "group_comparisons.csv",
        index=False
    )

    outliers.to_csv(
        folder / "outlier_assessment.csv",
        index=False
    )

    quality_report.to_csv(
        folder / "data_quality_assessment.csv",
        index=False
    )

    scan_summary.to_csv(
        folder / "scan_timeline.csv",
        index=False
    )

    print(
        "\nAll CSV results saved successfully."
    )


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 50)
    print("LIDAR ANALYSIS PIPELINE")
    print("=" * 50)

    # 1. Load data

    data, scan_summary = load_data(
        LIDAR_FOLDER
    )

    print(
        f"\nSample size: {len(data['range']):,}"
    )

    if len(data["range"]) == 0:

        raise ValueError(
            "No valid LiDAR measurements found."
        )

    # 2. Data quality assessment

    quality_report = check_data_quality(data)

    # 3. Descriptive statistics

    statistics = calculate_statistics(data)

    # 4. Correlation analysis

    correlations = calculate_correlations(data)

    # 5. Outlier assessment

    outliers = assess_outliers(data)

    # 6. Group comparisons

    groups = compare_groups(data)

    # 7. Generate static graphs

    generate_graphs(
        data,
        groups,
        OUTPUT_FOLDER
    )

    # 8. Generate animations

    generate_animations(
        scan_summary,
        OUTPUT_FOLDER
    )

    # 9. Save results

    save_results(
        statistics,
        correlations,
        groups,
        outliers,
        quality_report,
        scan_summary,
        OUTPUT_FOLDER
    )

    # 10. Display results

    print("\nDESCRIPTIVE STATISTICS")

    print(
        statistics.to_string(index=False)
    )

    print("\nCORRELATION RESULTS")

    print(
        correlations.to_string(index=False)
    )

    print("\nOUTLIER ASSESSMENT")

    print(
        outliers.to_string(index=False)
    )

    print("\nGROUP COMPARISONS")

    print(
        groups.to_string(index=False)
    )

    print("\nSCAN SUMMARY")

    print(
        f"Scans recorded: {len(scan_summary):,}"
    )

    print("\nPIPELINE COMPLETED.")


if __name__ == "__main__":

    main()
