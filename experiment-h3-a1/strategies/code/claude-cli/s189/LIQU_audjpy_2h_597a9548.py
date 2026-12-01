import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_min": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "mult_rango": (1.0, 4.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_min, n_atr, mult_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de n_atr barras previas a la actual (excluye la barra en curso/actual)
    atr = tr.rolling(n_atr).mean().shift(1)

    # Minimo de referencia para el barrido: minimo de low de las ultimas
    # n_min barras, sin incluir la barra actual
    min_ref = low.rolling(n_min).min().shift(1)

    # Nivel de salida: maximo de high de las ultimas n_atr barras previas
    # (se fija en el momento de una eventual entrada y no usa la barra actual)
    max_ref = high.rolling(n_atr).max().shift(1)

    # Mediana de volumen de las ultimas n_min barras, sin la actual
    vol_median = volume.rolling(n_min).median().shift(1)

    bar_range = high - low

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "min_ref": min_ref,
            "max_ref": max_ref,
            "vol_median": vol_median,
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_min, n_atr, mult_rango, hold_bars):
    ind = indicators(df, n_min, n_atr, mult_rango, hold_bars)

    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    min_ref = ind["min_ref"]
    max_ref = ind["max_ref"]
    atr = ind["atr"]
    vol_median = ind["vol_median"]
    bar_range = ind["bar_range"]

    # Condiciones de barrido rechazado, evaluadas todas sobre la barra ya cerrada
    cond_sweep = low < min_ref
    cond_recover = close > min_ref
    cond_violent = bar_range >= (mult_rango * atr)
    cond_volume = volume > vol_median

    setup = (cond_sweep & cond_recover & cond_violent & cond_volume).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup_vals = setup.to_numpy()
    close_vals = close.to_numpy()
    max_ref_vals = max_ref.to_numpy()

    in_position = False
    exit_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = (not math.isnan(exit_level)) and (close_vals[i] > exit_level)
            timed_out = bars_in_trade >= hold_bars
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                exit_level = np.nan
                bars_in_trade = 0
            continue

        if setup_vals[i]:
            level = max_ref_vals[i]
            if not math.isnan(level):
                entries.iloc[i] = True
                in_position = True
                exit_level = level
                bars_in_trade = 0

    return entries, exits