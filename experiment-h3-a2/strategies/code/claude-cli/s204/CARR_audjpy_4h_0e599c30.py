import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "pullback_n": (2, 20, "int"),
    "atr_n": (5, 30, "int"),
    "vol_max_ratio": (0.3, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_n, pullback_n, atr_n, vol_max_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Media móvil que define el "cruce sostenido" que cobra el carry
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Rango verdadero (True Range) y su media de atr_n barras
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Régimen de volatilidad: mediana de las últimas 100 barras del propio ATR
    atr_median100 = atr.rolling(100, min_periods=100).median()

    # Cierre de referencia para detectar el retroceso (pullback_n barras atrás)
    close_pullback_ref = close.shift(pullback_n)

    # Máximo de las pullback_n barras PREVIAS a la barra actual (no incluye la actual)
    # -> es el nivel que, al superarse tras una entrada, confirma que el retroceso
    #    se resolvió al alza (condición de salida (a)).
    pre_high = high.rolling(pullback_n, min_periods=pullback_n).max().shift(1)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "atr_median100": atr_median100,
            "close_pullback_ref": close_pullback_ref,
            "pre_high": pre_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, pullback_n, atr_n, vol_max_ratio, hold_max):
    ind = indicators(df, ma_n, pullback_n, atr_n, vol_max_ratio, hold_max)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condiciones de entrada (vectorizadas, solo con datos hasta la barra actual)
    cond_above_ma = close > ind["ma"]
    cond_pullback = close < ind["close_pullback_ref"]
    cond_vol_compressed = ind["atr"] < (ind["atr_median100"] * vol_max_ratio)
    entry_signal = cond_above_ma & cond_pullback & cond_vol_compressed & ind["pre_high"].notna()

    # Condición de desapalancamiento (para la salida (c))
    cond_vol_expansion = ind["atr"] > (ind["atr_median100"] * 2.0)

    close_vals = close.values
    pre_high_vals = ind["pre_high"].values
    entry_ok_vals = entry_signal.values
    vol_exp_vals = cond_vol_expansion.values

    in_position = False
    entry_idx = -1
    exit_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_ok_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                exit_level = pre_high_vals[i]
        else:
            bars_held = i - entry_idx
            exit_now = False

            # (a) el retroceso se resolvió al alza: el carry ya se cobró
            if not np.isnan(exit_level) and close_vals[i] > exit_level:
                exit_now = True
            # (b) tiempo máximo de tenencia agotado
            elif bars_held >= hold_max:
                exit_now = True
            # (c) episodio de desapalancamiento: salir sin esperar
            elif bool(vol_exp_vals[i]):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

    return entries, exits