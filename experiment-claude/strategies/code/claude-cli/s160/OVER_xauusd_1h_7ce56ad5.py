import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 23, "int"),
    "vol_lookback": (10, 50, "int"),
    "umbral_compresion": (0.5, 1.5, "float"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, hora_cierre, vol_lookback, umbral_compresion, hold_bars):
    hour = df.index.hour
    is_close_hour = pd.Series(hour == hora_cierre, index=df.index)

    vol = df["volume"].astype(float)

    # Serie de volumen solo en las barras de la hora de cierre; NaN en el resto.
    vol_at_hour = vol.where(is_close_hour)
    subset = vol_at_hour.dropna()

    # Mediana de las vol_lookback barras PREVIAS a la misma hora (shift(1) evita
    # incluir la barra actual, dropna() ya garantiza que solo miramos barras
    # ya cerradas de esa hora concreta -> sin look-ahead).
    min_periods = max(3, vol_lookback // 3)
    median_same_hour = (
        subset.shift(1).rolling(window=vol_lookback, min_periods=min_periods).median()
    )
    median_full = median_same_hour.reindex(df.index)

    vol_ratio = vol / median_full

    out = pd.DataFrame(
        {
            "is_close_hour": is_close_hour.astype(int),
            "tick_volume": vol,
            "mediana_vol_misma_hora": median_full,
            "ratio_vol_vs_mediana": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, vol_lookback, umbral_compresion, hold_bars):
    ind = indicators(df, hora_cierre, vol_lookback, umbral_compresion, hold_bars)

    is_close_hour = ind["is_close_hour"] == 1
    tiene_mediana = ind["mediana_vol_misma_hora"].notna()
    compresion_tics = ind["ratio_vol_vs_mediana"] < umbral_compresion

    entries = (is_close_hour & tiene_mediana & compresion_tics).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_pos = np.flatnonzero(entries.to_numpy())
    exit_pos = entry_pos + hold_bars
    exit_pos = exit_pos[exit_pos < n]
    if len(exit_pos) > 0:
        exits.iloc[exit_pos] = True

    return entries, exits