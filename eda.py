import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr


DATA_DIR = Path(__file__).parent / "data"


def load_raw_data(subject):
    paths = {
        "mat": DATA_DIR / "student-mat.csv",
        "por": DATA_DIR / "student-por.csv",
    }
    if subject not in paths:
        raise ValueError("subject must be 'mat' or 'por'")
    return pd.read_csv(paths[subject], sep=";")


def run_eda(subject, output_dir="outputs/eda"):
    data = load_raw_data(subject)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data["fail"] = (data["G3"] < 10).astype(int)
    distribution = (
        data["G3"]
        .value_counts()
        .sort_index()
        .rename_axis("G3")
        .reset_index(name="count")
    )
    distribution["percentage"] = distribution["count"] / len(data)
    distribution.to_csv(output_path / f"{subject}_target_distribution.csv", index=False)

    numeric_features = ["failures", "absences", "studytime", "Medu"]
    point_biserial_rows = []
    for feature in numeric_features:
        coefficient, p_value = pointbiserialr(data["fail"], data[feature])
        point_biserial_rows.append(
            {"feature": feature, "correlation": coefficient, "p_value": p_value}
        )
    pd.DataFrame(point_biserial_rows).to_csv(
        output_path / f"{subject}_point_biserial.csv", index=False
    )

    categorical_features = ["higher", "school", "sex", "internet"]
    chi_square_rows = []
    for feature in categorical_features:
        table = pd.crosstab(data[feature], data["fail"])
        chi2, p_value, degrees_of_freedom, _ = chi2_contingency(table)
        chi_square_rows.append(
            {
                "feature": feature,
                "chi2": chi2,
                "p_value": p_value,
                "degrees_of_freedom": degrees_of_freedom,
            }
        )
    pd.DataFrame(chi_square_rows).to_csv(
        output_path / f"{subject}_chi_square.csv", index=False
    )

    plt.figure(figsize=(7, 5))
    data["G3"].value_counts().sort_index().plot.bar(color="steelblue")
    plt.xlabel("Final grade (G3)")
    plt.ylabel("Number of students")
    plt.title(f"Final Grade Distribution - {subject}")
    plt.tight_layout()
    plt.savefig(output_path / f"{subject}_g3_distribution.png", dpi=150)
    plt.close()

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exploratory analysis of student data")
    parser.add_argument("--subject", choices=["mat", "por"], required=True)
    parser.add_argument("--output-dir", default="outputs/eda")
    args = parser.parse_args()
    print(run_eda(args.subject, args.output_dir))
