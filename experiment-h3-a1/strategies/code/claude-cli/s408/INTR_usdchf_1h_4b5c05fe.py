import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_eu": (4, 10, "int"),
    "umbral_eu": (0.0005, 0.006, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, h_eu, umbral_eu, hold_bars, stop_atr):
    us_start_hour = (h_eu + 4) % 24

    is_us_start = (df.index.hour == us_start_hour)

    # Europe block = las 4 barras cerradas que terminan en la barra anterior
    # a la de arranque americano: [h_eu, h_eu+1, h_eu+2, h_eu+3].
    # Respecto a la barra actual (c = h_eu+4): open de h_eu = shift(4),
    # close de h_eu+3 = shift(1). Todo información ya cerrada.
    open_eu_start = df["open"].shift(4)
    close_eu_end = df["close"].shift(1)
    ret_eu = close_eu_end / open_eu_start - 1.0

    high_eu = df["high"].rolling(4).max().shift(1)
    low_eu = df["low"].rolling(4).min().shift(1)
    range_eu = high_eu - low_eu
    rel_range_eu = range_eu / close_eu_end.replace(0, np.nan)

    # Mediana del rango relativo en las últimas 20 ocurrencias de la MISMA
    # franja (solo evaluado en barras de arranque americano), sin usar la
    # observación actual (shift(1) sobre la subserie).
    rel_range_us_only = rel_range_eu.where(is_us_start)
    sub = rel_range_us_only.dropna()
    median_sub = sub.rolling(20, min_periods=5).median().shift(1)
    median_range_eu = median_sub.reindex(df.index)
    median_range_eu = median_range_eu.ffill()

    # ATR(14) causal, usando solo barras ya cerradas antes de la entrada.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_eu"] = ret_eu
    out["rel_range_eu"] = rel_range_eu
    out["median_range_eu"] = median_range_eu
    out["atr14"] = atr14
    out["is_us_start"] = is_us_start.astype(float)
    out["day_fits"] = float((us_start_hour + hold_bars) <= 23)
    return out


def generate_signals(df, h_eu, umbral_eu, hold_bars, stop_atr):
    ind = indicators(df, h_eu, umbral_eu, hold_bars, stop_atr)

    us_start_hour = (h_eu + 4) % 24
    day_fits = (us_start_hour + hold_bars) <= 23

    cond_bearish = ind["ret_eu"] < -umbral_eu
    cond_range_ok = ind["rel_range_eu"] < (1.5 * ind["median_range_eu"])

    raw_entries = (
        (ind["is_us_start"] > 0.5)
        & cond_bearish.fillna(False)
        & cond_range_ok.fillna(False)
        & day_fits
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    close = df["close"].values
    open_ = df["open"].values
    atr_vals = ind["atr14"].values
    raw_idx = np.where(raw_entries.values)[0]

    for i in raw_idx:
        if i + hold_bars >= n:
            continue
        entry_price = open_[i]
        atr_i = atr_vals[i]
        stop_level = entry_price - stop_atr * atr_i if np.isfinite(atr_i) else -np.inf

        entries.iloc[i] = True

        exit_pos = i + hold_bars
        if np.isfinite(stop_level):
            window_low = low[i + 1 : i + hold_bars + 1]
            hit = np.where(window_low <= stop_level)[0]
            if len(hit) > 0:
                exit_pos = i + 1 + hit[0]

        exits.iloc[exit_pos] = True

    return entries, exits