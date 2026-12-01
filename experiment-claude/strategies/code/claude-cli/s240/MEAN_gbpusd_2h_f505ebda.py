import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_banda": (10, 40, "int"),
    "n_sd": (1.0, 3.0, "float"),
    "periodo_contraccion": (3, 15, "int"),
    "factor_contraccion": (0.5, 0.95, "float"),
    "barras_maximas": (5, 60, "int"),
}


def indicators(df, periodo_banda, n_sd, periodo_contraccion, factor_contraccion, barras_maximas):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mid = close.rolling(periodo_banda, min_periods=periodo_banda).mean()
    sd = close.rolling(periodo_banda, min_periods=periodo_banda).std()

    rng = high - low

    # Contracción medida ESTRICTAMENTE antes de la barra actual (shift(1)):
    # así la barra de ruptura, que tiene rango grande, nunca contamina la
    # media que define "mercado adormecido". Excluirla es lo que evita que
    # la condición de contracción y la de extensión se anulen entre sí.
    baseline_periodo = 50
    rng_mean_reciente = rng.rolling(periodo_contraccion, min_periods=periodo_contraccion).mean().shift(1)
    rng_mean_base = rng.rolling(baseline_periodo, min_periods=baseline_periodo).mean().shift(1)
    contraction_ratio = rng_mean_reciente / rng_mean_base

    sma200 = close.rolling(200, min_periods=200).mean()

    lower_band = mid - n_sd * sd
    stop_band = mid - 2.5 * n_sd * sd

    out = pd.DataFrame(index=df.index)
    out["mid"] = mid
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["rng"] = rng
    out["rng_mean_reciente"] = rng_mean_reciente
    out["rng_mean_base"] = rng_mean_base
    out["contraction_ratio"] = contraction_ratio
    out["sma200"] = sma200
    return out


def generate_signals(df, periodo_banda, n_sd, periodo_contraccion, factor_contraccion, barras_maximas):
    ind = indicators(df, periodo_banda, n_sd, periodo_contraccion, factor_contraccion, barras_maximas)
    close = df["close"]

    cond_extension = close < ind["lower_band"]
    cond_contraccion = ind["contraction_ratio"] < factor_contraccion
    cond_tendencia = close > ind["sma200"]

    raw_entry = (cond_extension & cond_contraccion & cond_tendencia).fillna(False)

    n = len(df)
    close_vals = close.values
    mid_vals = ind["mid"].values
    stop_vals = ind["stop_band"].values
    entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            mid_i = mid_vals[i]
            stop_i = stop_vals[i]

            exit_now = False
            if not np.isnan(mid_i) and c >= mid_i:
                exit_now = True
            if not np.isnan(stop_i) and c < stop_i:
                exit_now = True
            if bars_in_trade >= barras_maximas:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits