import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (11, 15, "int"),
    "quantil_tics": (0.10, 0.40, "float"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "lookback_sesiones": (20, 90, "int"),
}


def _hourly_rank_stats(df, lookback_sesiones):
    """Para cada barra, calcula el cuantil (percentil 0-1) y la mediana del
    volumen de tics de esa MISMA hora del dia, usando solo las ultimas
    `lookback_sesiones` observaciones anteriores a la barra actual (sin la
    barra actual: shift(1) antes de aplicar la ventana)."""
    hours = df.index.hour
    vol = df["volume"]

    percentile_of_last = pd.Series(index=df.index, dtype=float)
    median_of_last = pd.Series(index=df.index, dtype=float)

    for h in np.unique(hours):
        mask = hours == h
        idx_h = df.index[mask]
        vol_h = vol.loc[idx_h]
        # Solo informacion pasada: desplazamos una posicion dentro de esta hora
        vol_h_prev = vol_h.shift(1)
        roll_med = vol_h_prev.rolling(lookback_sesiones, min_periods=5).median()

        def _pct_rank(window_vals):
            # window_vals incluye el valor actual (ya desplazado -> es pasado)
            if len(window_vals) < 5:
                return np.nan
            current = window_vals[-1]
            past = window_vals[:-1]
            return float((past < current).mean())

        roll_pct = vol_h_prev.rolling(lookback_sesiones, min_periods=5).apply(
            lambda w: (w[:-1] < w[-1]).mean() if len(w) >= 5 else np.nan,
            raw=True,
        )

        percentile_of_last.loc[idx_h] = roll_pct
        median_of_last.loc[idx_h] = roll_med

    return percentile_of_last, median_of_last


def indicators(df, hora_inicio, quantil_tics, hold_bars, stop_atr, lookback_sesiones):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    vol_percentile, vol_median = _hourly_rank_stats(df, lookback_sesiones)

    hour = pd.Series(df.index.hour, index=df.index)
    ventana_horaria = (hour >= hora_inicio) & (hour < hora_inicio + 2)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_percentile_misma_hora"] = vol_percentile
    out["vol_median_misma_hora"] = vol_median
    out["ventana_horaria"] = ventana_horaria.astype(bool)
    out["volume"] = df["volume"]
    return out


def generate_signals(df, hora_inicio, quantil_tics, hold_bars, stop_atr, lookback_sesiones):
    ind = indicators(df, hora_inicio, quantil_tics, hold_bars, stop_atr, lookback_sesiones)

    liquidez_colapsada = ind["vol_percentile_misma_hora"] <= quantil_tics
    cierre_tercio_inferior = ind["close_pos_in_range"] <= 0.33
    en_ventana = ind["ventana_horaria"]

    entry_cond = (
        en_ventana
        & liquidez_colapsada
        & cierre_tercio_inferior
        & ind["vol_percentile_misma_hora"].notna()
        & ind["close_pos_in_range"].notna()
        & ind["atr14"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr14"].values
    vol_vals = ind["volume"].values
    vol_median_vals = ind["vol_median_misma_hora"].values
    entry_cond_vals = entry_cond.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            bars_held = i - entry_idx
            flujo_volvio = (
                not np.isnan(vol_median_vals[i])
                and vol_vals[i] > vol_median_vals[i]
            )
            stop_tocado = (
                not np.isnan(atr_vals[entry_idx])
                and close[i] <= entry_price - stop_atr * atr_vals[entry_idx]
            )
            tiempo_cumplido = bars_held >= hold_bars

            if flujo_volvio or stop_tocado or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits