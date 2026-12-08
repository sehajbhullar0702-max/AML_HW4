"""Build the HW4 stock and manager tables offline (Python 3, NumPy, pandas)."""

import argparse
import os
from pathlib import Path

# Use one BLAS thread for consistent floating-point decompositions.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


CUTOFF = "2026-03-02"
LATENT_DIM = 12
IPO_STYLE_WEIGHT = 0.8
WARM_BREADTH_WEIGHT = 0.35
WARM_CONTENT_WEIGHT = 0.8
COLD_CONTENT_WEIGHT = 0.60
LEXICAL_ANCHOR_WEIGHT = 0.65
IPO_HISTORY_WEIGHT = 0.60

# Literal, generic industry cues. A name without a match gets a zero prior.
NAME_CUES = (
    r"\b(?:pharma\w*|therapeutic\w*|medicines?|biopharma\w*)\b",
    r"\b(?:medical|surgical|dental|imaging|bioscien\w*|biomedical|health\w*)\b",
    r"\b(?:bank\w*|banc\w*|wealth\w*|capital|financial|finance)\b",
    r"\b(?:pay\w*|payment\w*|blockchain|insurance|credit)\b",
    r"\b(?:energy|power|electric|oil|gas|petroleum|drilling)\b",
    r"\b(?:mining|mineral\w*|metals?|materials?|refining|steel|silver)\b",
    r"\b(?:aerospace|defense|defence|aviation|space|rocket\w*)\b",
    r"\b(?:micro\w*|semiconductor\w*|chip\w*|electronic\w*|devices?)\b",
    r"\b(?:software|networks?|mobile|digital|comput\w*|cloud|data|analytics)\b",
    r"\b(?:infrastructure|logistics|transport\w*|equipment|automation|industrial\w*)\b",
    r"\b(?:food\w*|coffee|beverage\w*|retail\w*|restaurant\w*)\b",
)


def normalized_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def vector_pairs(manager_features, stock_features):
    """Give each side its own padding axis while preserving cross dot products."""
    managers = manager_features / max(1.0, np.linalg.norm(manager_features, axis=1).max())
    stocks = stock_features / max(1.0, np.linalg.norm(stock_features, axis=1).max())
    manager_pad = np.sqrt(np.maximum(0, 1 - (managers ** 2).sum(axis=1)))
    stock_pad = np.sqrt(np.maximum(0, 1 - (stocks ** 2).sum(axis=1)))
    manager_vectors = np.column_stack((managers, manager_pad, np.zeros(len(managers))))
    stock_vectors = np.column_stack((stocks, np.zeros(len(stocks)), stock_pad))
    return manager_vectors, stock_vectors


class Dataset:
    def __init__(self, directory):
        self.companies = pd.read_csv(directory / "companies.csv", dtype=str).set_index("stock_id")
        self.managers = pd.read_csv(directory / "manager_info.csv", dtype=str).set_index("manager_id")
        self.filings = pd.read_csv(directory / "filings.csv", dtype=str)
        self.holdings = pd.read_csv(directory / "holdings.csv", dtype={"value_usd": float})
        self.quarters = sorted(self.filings["quarter_end"].unique())
        self.established = self.companies["status"].eq("established").to_numpy()
        self.listings = self.companies["listing_date"].fillna("0000-00-00").to_numpy()
        self.name_features = np.column_stack([
            self.companies["company_name"].str.contains(cue, case=False, regex=True).to_numpy()
            for cue in NAME_CUES
        ]).astype(float)

    def quarter(self, quarter_end, as_of):
        reports = self.filings.loc[
            self.filings["quarter_end"].eq(quarter_end) & self.filings["filing_date"].le(as_of),
            "manager_id",
        ]
        positions = self.holdings.loc[
            self.holdings["quarter_end"].eq(quarter_end)
            & self.holdings["filing_date"].le(as_of)
            & self.holdings["manager_id"].isin(reports)
            & self.holdings["value_usd"].gt(0),
            ["manager_id", "stock_id", "value_usd"],
        ]
        values = np.zeros((len(self.managers), len(self.companies)))
        values[
            self.managers.index.get_indexer(positions["manager_id"]),
            self.companies.index.get_indexer(positions["stock_id"]),
        ] = positions["value_usd"].to_numpy()
        return self.managers.index.isin(reports), values


def fit(data, as_of, ipo_weight=IPO_STYLE_WEIGHT, breadth_weight=WARM_BREADTH_WEIGHT,
        warm_weight=WARM_CONTENT_WEIGHT, cold_weight=COLD_CONTENT_WEIGHT,
        anchor_weight=LEXICAL_ANCHOR_WEIGHT, history_weight=IPO_HISTORY_WEIGHT):
    shape = (len(data.managers), len(data.companies))
    exposures = np.zeros(shape, dtype=float)
    positives = np.zeros(shape, dtype=float)
    ipo_positives = np.zeros(len(data.managers), dtype=float)
    ipo_exposures = np.zeros(len(data.managers), dtype=float)
    concentration_sum = np.zeros(len(data.managers))
    concentration_weight = np.zeros(len(data.managers))
    for age, quarter_end in enumerate(reversed([q for q in data.quarters if q <= as_of])):
        filed, values = data.quarter(quarter_end, as_of)
        held = values > 0
        eligible = data.listings <= quarter_end
        weight = 0.75 ** age
        established_values = values[:, data.established]
        total_value = established_values.sum(axis=1)
        shares = established_values / np.maximum(total_value[:, None], 1)
        concentration_sum += weight * (shares ** 2).sum(axis=1)
        concentration_weight += weight * (total_value > 0)
        exposures += weight * (filed[:, None] & eligible)
        positives += weight * (held & eligible)
        first_report = (~data.established) & (data.listings > "2025-06-30")
        prior_quarter = max((q for q in data.quarters if q < quarter_end), default="0000-00-00")
        first_report &= (data.listings > prior_quarter) & eligible
        ipo_positives += weight * held[:, first_report].sum(axis=1)
        ipo_exposures += weight * filed * first_report.sum()

    market_rate = (positives.sum(axis=0) + 0.5) / (exposures.sum(axis=0) + 1)
    holding_rate = (positives + market_rate) / (exposures + 1)
    breadth = holding_rate[:, data.established].mean(axis=1)
    breadth_signal = 2 * pd.Series(breadth).rank(pct=True).to_numpy() - 1

    # Blend portfolio concentration with first-quarter IPO participation.
    observed = concentration_weight > 0
    concentration = np.divide(concentration_sum, concentration_weight, where=observed,
                              out=np.zeros_like(concentration_sum))
    concentration[~observed] = np.median(concentration[observed]) if observed.any() else 0
    concentration_signal = 2 * pd.Series(concentration).rank(pct=True).to_numpy() - 1
    ipo_prior = (ipo_positives.sum() + 1) / (ipo_exposures.sum() + 100)
    ipo_rate = (ipo_positives + 12 * ipo_prior) / (ipo_exposures + 12)
    history_signal = 2 * pd.Series(ipo_rate).rank(pct=True).to_numpy() - 1
    history_reliability = history_weight * ipo_exposures / (ipo_exposures + 12)
    ipo_signal = (1 - history_reliability) * concentration_signal + history_reliability * history_signal

    # Remove a rank-one ownership baseline before learning stock preferences.
    breadth_ratio = breadth / breadth.mean()
    expected = np.minimum(breadth_ratio[:, None] * market_rate, 0.95)
    residual = (holding_rate - expected) / np.sqrt(np.maximum(market_rate, 0.025))
    residual[exposures == 0] = 0
    left, singular, right = np.linalg.svd(residual[:, data.established], full_matrices=False)
    left = left[:, :LATENT_DIM]
    singular = singular[:LATENT_DIM]
    right = right[:LATENT_DIM]
    # Fix SVD signs using the largest-magnitude loading in each component.
    signs = np.sign(right[np.arange(LATENT_DIM), np.abs(right).argmax(axis=1)])
    left *= signs
    manager_latent = normalized_rows(left * np.sqrt(singular))
    stock_latent = normalized_rows((residual.T @ left) / np.sqrt(singular))
    supported = (positives > 0).sum(axis=0)

    # Use weighted averages of same-cue stock vectors, excluding each stock itself.
    names = normalized_rows(data.name_features)
    similarity = names @ names.T
    np.fill_diagonal(similarity, 0)
    reliability = np.minimum(supported / 6, 1)
    similarity *= reliability
    prior = (similarity @ stock_latent) / np.maximum(similarity.sum(axis=1, keepdims=True), 1)
    observation_weight = supported / (supported + 5)
    observation_weight[data.established] = 1
    mixed = (observation_weight[:, None] * stock_latent
             + (1 - observation_weight[:, None]) * anchor_weight * prior)
    latent_scale = np.where(data.established, warm_weight,
                            cold_weight + (warm_weight - cold_weight) * observation_weight)
    stock_features = np.column_stack((
        (~data.established) * ipo_weight,
        data.established * breadth_weight,
        mixed * latent_scale[:, None],
    ))
    manager_features = np.column_stack((ipo_signal, breadth_signal, manager_latent))
    return vector_pairs(manager_features, stock_features)


def write_table(path, index, vectors):
    columns = [f"d{i}" for i in range(1, 17)]
    pd.DataFrame(vectors, index=index, columns=columns).to_csv(
        path, float_format="%.10f", lineterminator="\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    data = Dataset(args.data_dir)
    managers, stocks = fit(data, CUTOFF)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "stocks.csv", data.companies.index, stocks)
    write_table(args.output_dir / "managers.csv", data.managers.index, managers)


if __name__ == "__main__":
    main()
