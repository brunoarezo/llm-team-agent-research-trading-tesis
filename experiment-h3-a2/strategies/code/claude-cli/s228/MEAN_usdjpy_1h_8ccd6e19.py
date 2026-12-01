import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "tick_mult": (1.2, 4.0, "float"),
    "sma_n": (20, 120, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, k, vol_n, tick_mult, sma_n, hold_max):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    # Retorno acumulado (log) de las últimas 3 barras
    ret3 = np.log(close / close.shift(3))

    # Desviación típica del retorno de 3 barras sobre las vol_n barras previas
    # (excluye la barra actual para no calcular el umbral con el propio dato que evalúa)
    ret3_std = ret3.shift(1).rolling(vol_n).std()

    # Media de tics (volumen) de las vol_n barras previas
    vol_ma = volume.shift(1).rolling(vol_n).mean()

    # Media móvil de tendencia
    sma = close.rolling(sma_n).mean()

    # Máximo de las 3 barras previas a la barra actual (nivel de referencia de salida)
    ref_high3 = high.shift(1).rolling(3).max()

    out = pd.DataFrame(
        {
            "ret3": ret3,
            "ret3_std": ret3_std,
            "vol_ma": vol_ma,
            "sma": sma,
            "ref_high3": ref_high3,
            "volume": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, vol_n, tick_mult, sma_n, hold_max):
    ind = indicators(df, k, vol_n, tick_mult, sma_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    cond_shift = ind["ret3"] < (-k * ind["ret3_std"])
    cond_tick = volume > (tick_mult * ind["vol_ma"])
    cond_trend = close > ind["sma"]

    valid = ind["ret3_std"].notna() & ind["vol_ma"].notna() & ind["sma"].notna() & ind["ref_high3"].notna()

    raw_entry = (cond_shift & cond_tick & cond_trend & valid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    ref_high3_vals = ind["ref_high3"].to_numpy()

    in_position = False
    bars_held = 0
    ref_level = np.nan
    hold_max_int = int(hold_max)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > ref_level or bars_held >= hold_max_int:
                exits.iloc[i] = True
                in_position = False
                ref_level = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                ref_level = ref_high3_vals[i]
                bars_held = 0

    return entries, exits