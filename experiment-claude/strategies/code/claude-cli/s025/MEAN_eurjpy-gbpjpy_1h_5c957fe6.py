import pandas as pd
import numpy as np

# Ventana fija (no es un parámetro libre) usada solo para estimar el percentil
# histórico de la volatilidad del spread: ~6 meses de barras de 1h.
_VOL_LOOKBACK_BARS = 24 * 180


PARAM_SPACE = {
    "ventana": (24, 240, "int"),      # lookback del z-score (~1 a 10 días en barras de 1h)
    "entry_z": (0.5, 3.0, "float"),   # umbral de entrada en desviaciones típicas
    "exit_z": (0.0, 1.5, "float"),    # umbral de salida por reversión a la media
    "max_bars": (24, 240, "int"),     # stop temporal: barras máximas en la operación
    "vol_pct": (0.05, 0.5, "float"),  # percentil mínimo de volatilidad del spread para operar
}


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return idx.sort_values()


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pct):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    ratio = np.log(close_a) - np.log(close_b)
    ratio_mean = ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = ratio.rolling(ventana, min_periods=ventana).std()
    zscore = (ratio - ratio_mean) / ratio_std

    min_periods_vol = max(20, int(_VOL_LOOKBACK_BARS * 0.3))
    vol_threshold = ratio_std.rolling(
        _VOL_LOOKBACK_BARS, min_periods=min_periods_vol
    ).quantile(vol_pct)
    vol_ok = ratio_std > vol_threshold

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "zscore": zscore,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pct):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pct)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        ok = vol_ok[i]
        if np.isnan(zi) or (not isinstance(ok, (bool, np.bool_)) and pd.isna(ok)):
            continue

        if state == 0:
            if bool(ok) and zi < -entry_z:
                entries_long[i] = True
                state = 1
                bars_in_trade = 0
            elif bool(ok) and zi > entry_z:
                entries_short[i] = True
                state = -1
                bars_in_trade = 0
        elif state == 1:
            bars_in_trade += 1
            if abs(zi) < exit_z or bars_in_trade >= max_bars:
                exits_long[i] = True
                state = 0
                bars_in_trade = 0
        elif state == -1:
            bars_in_trade += 1
            if abs(zi) < exit_z or bars_in_trade >= max_bars:
                exits_short[i] = True
                state = 0
                bars_in_trade = 0

    entries_long_s = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long_s = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short_s = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short_s = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s