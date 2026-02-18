import argparse
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_parquet_zip(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".parquet")]
        if not names:
            raise FileNotFoundError(f"No parquet in {path}")
        data = zf.read(names[0])
    return pl.read_parquet(BytesIO(data))


def save_parquet_zip(df: pl.DataFrame, output_path: Path, force: bool) -> None:
    if output_path.exists() and not force:
        print(f"skip existing: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = output_path.with_suffix("")
    df.write_parquet(parquet_path)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(parquet_path, arcname=parquet_path.name)
    try:
        parquet_path.unlink()
    except OSError:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize schedule from forecasts.")
    parser.add_argument("--sscode", required=True, type=str)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-seg-len", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        pl.col("forecastdate").str.strptime(pl.Date, strict=False, exact=False).alias("forecastdate")
    )
    df = df.with_columns(
        pl.col("forecastdate").dt.month().alias("month"),
        pl.col("forecastdate").dt.weekday().alias("weekday"),
    )
    return df


def fit_model(df: pl.DataFrame) -> tuple[Pipeline, pl.DataFrame]:
    df = df.with_columns(
        pl.col("power_act").fill_null(0).alias("power_act"),
        pl.col("avc_act").fill_null(0).alias("avc_act"),
        pl.col("power_fcst").fill_null(0).alias("power_fcst"),
        pl.col("avc_fcst").fill_null(0).alias("avc_fcst"),
        pl.col("windspeed_fcst").fill_null(0).alias("windspeed_fcst"),
    )
    df = df.with_columns(
        (pl.col("power_act") - pl.col("power_fcst")).abs().alias("loss_power"),
        (pl.col("avc_act") - pl.col("avc_fcst")).abs().alias("loss_avc"),
    )
    df = df.with_columns((pl.col("loss_power") + pl.col("loss_avc")).alias("loss"))

    feature_cols = [
        "forecastslot",
        "month",
        "weekday",
        "power_fcst",
        "avc_fcst",
        "windspeed_fcst",
        "facode",
    ]
    pdf = df.select(feature_cols + ["loss"]).to_pandas()

    X = pdf[feature_cols]
    y = pdf["loss"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["facode"]),
        ],
        remainder="passthrough",
    )

    model = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.1,
        max_iter=200,
        random_state=42,
    )

    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(X, y)

    return pipe, df


def build_cost_matrix(df: pl.DataFrame, model: Pipeline) -> tuple[np.ndarray, list[str], pl.DataFrame]:
    feature_cols = [
        "forecastslot",
        "month",
        "weekday",
        "power_fcst",
        "avc_fcst",
        "windspeed_fcst",
        "facode",
    ]
    pdf = df.select(feature_cols).to_pandas()
    preds = model.predict(pdf)
    df = df.with_columns(pl.Series("pred_loss", preds))

    # Sort by forecastdate + forecastslot to define timeline
    df = df.sort(["forecastdate", "forecastslot"])

    slots = (
        df.select(["forecastdate", "forecastslot", "forecastdt_slot"])
        .unique()
        .sort(["forecastdate", "forecastslot"])
    )
    slot_keys = slots["forecastdt_slot"].to_list()

    facodes = sorted(df["facode"].unique())
    facode_index = {f: i for i, f in enumerate(facodes)}

    T = len(slot_keys)
    F = len(facodes)
    cost = np.full((T, F), np.inf, dtype=float)

    # map from slot key to row index in timeline
    slot_index = {k: i for i, k in enumerate(slot_keys)}

    for row in df.select(["forecastdt_slot", "facode", "pred_loss"]).iter_rows():
        slot_key, facode, loss = row
        t = slot_index.get(slot_key)
        f = facode_index.get(facode)
        if t is not None and f is not None:
            cost[t, f] = float(loss)

    return cost, facodes, slots


def optimize_sequence(cost: np.ndarray, min_len: int) -> list[int]:
    T, F = cost.shape
    K = min_len
    big = 1e18

    dp = np.full((T, F, K), big, dtype=float)
    prev_f = np.full((T, F, K), -1, dtype=int)
    prev_k = np.full((T, F, K), -1, dtype=int)

    # init
    for f in range(F):
        dp[0, f, 0] = cost[0, f]

    for t in range(1, T):
        for f in range(F):
            c = cost[t, f]
            if not np.isfinite(c):
                continue
            # stay same facode
            for k in range(K):
                if not np.isfinite(dp[t - 1, f, k]):
                    continue
                nk = min(k + 1, K - 1)
                val = dp[t - 1, f, k] + c
                if val < dp[t, f, nk]:
                    dp[t, f, nk] = val
                    prev_f[t, f, nk] = f
                    prev_k[t, f, nk] = k

            # switch facode only if run length >= min_len (k == K-1)
            for pf in range(F):
                if pf == f:
                    continue
                if not np.isfinite(dp[t - 1, pf, K - 1]):
                    continue
                val = dp[t - 1, pf, K - 1] + c
                if val < dp[t, f, 0]:
                    dp[t, f, 0] = val
                    prev_f[t, f, 0] = pf
                    prev_k[t, f, 0] = K - 1

    # choose best ending state
    end_f, end_k = None, None
    best = big
    for f in range(F):
        for k in range(K):
            if dp[T - 1, f, k] < best:
                best = dp[T - 1, f, k]
                end_f, end_k = f, k

    if end_f is None:
        raise ValueError("No feasible sequence found")

    # backtrack
    seq = [0] * T
    f, k = end_f, end_k
    for t in range(T - 1, -1, -1):
        seq[t] = f
        pf = prev_f[t, f, k]
        pk = prev_k[t, f, k]
        if pf == -1:
            break
        f, k = pf, pk

    return seq


def main() -> None:
    args = parse_args()

    base_dir = args.input_dir or (Path("filtered_data") / args.sscode / "final")
    output_dir = args.output_dir or base_dir

    input_zip = base_dir / "forecast_schedule_actual_merged_final.parquet.zip"
    df = load_parquet_zip(input_zip)

    df = build_features(df)
    model, df = fit_model(df)

    cost, facodes, slots = build_cost_matrix(df, model)
    seq = optimize_sequence(cost, args.min_seg_len)

    # Build optimized output
    slot_keys = slots["forecastdt_slot"].to_list()
    facode_opt = [facodes[i] for i in seq]
    opt_df = pl.DataFrame({
        "forecastdt_slot": slot_keys,
        "facode_opt": facode_opt,
    })

    # Attach selected forecast values
    sel = df.select(
        [
            "forecastdt_slot",
            "facode",
            "forecastdate",
            "forecastslot",
            "power_fcst",
            "avc_fcst",
            "windspeed_fcst",
            "power_act",
            "avc_act",
        ]
    )

    opt_df = opt_df.join(sel, left_on=["forecastdt_slot", "facode_opt"], right_on=["forecastdt_slot", "facode"], how="left")

    # Baseline scheduled values if present
    if "power_sched" in df.columns and "avc_sched" in df.columns:
        sched_sel = df.select(["forecastdt_slot", "power_sched", "avc_sched"]).unique()
        opt_df = opt_df.join(sched_sel, on="forecastdt_slot", how="left")

    # Compute summary deltas
    opt_df = opt_df.with_columns(
        (pl.col("power_act") - pl.col("power_fcst")).abs().alias("abs_err_power_opt"),
        (pl.col("avc_act") - pl.col("avc_fcst")).abs().alias("abs_err_avc_opt"),
    )

    if "power_sched" in opt_df.columns and "avc_sched" in opt_df.columns:
        opt_df = opt_df.with_columns(
            (pl.col("power_act") - pl.col("power_sched")).abs().alias("abs_err_power_sched"),
            (pl.col("avc_act") - pl.col("avc_sched")).abs().alias("abs_err_avc_sched"),
        )

    final_df = opt_df.sort(["forecastdate", "forecastslot"]).with_row_index("index")

    out_name = "forecast_schedule_actual_merged_final_optimized"
    save_parquet_zip(final_df, output_dir / f"{out_name}.parquet.zip", force=args.force)
    final_df.write_csv(output_dir / f"{out_name}.csv")

    # Summary
    total_opt = final_df.select([
        pl.col("abs_err_power_opt").sum().alias("sum_abs_err_power_opt"),
        pl.col("abs_err_avc_opt").sum().alias("sum_abs_err_avc_opt"),
    ])
    print(total_opt.to_dicts())
    if "abs_err_power_sched" in final_df.columns:
        total_sched = final_df.select([
            pl.col("abs_err_power_sched").sum().alias("sum_abs_err_power_sched"),
            pl.col("abs_err_avc_sched").sum().alias("sum_abs_err_avc_sched"),
        ])
        print(total_sched.to_dicts())


if __name__ == "__main__":
    main()
