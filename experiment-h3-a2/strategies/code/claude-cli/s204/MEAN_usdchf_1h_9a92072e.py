import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # ventana para ATR y para la media de volumen
    "imp_n": (2, 12, "int"),        # barras del desplazamiento vertical
    "rango_mult": (0.5, 3.0, "float"),  # múltiplo de ATR que define "caída vertical"
    "vol_mult": (1.0, 3.5, "float"),    # múltiplo de volumen medio que define el pico de t-1
    "hold_max": (5, 60, "int"),     # barras máximas en posición
}


def indicators(df, atr_n, imp_n, rango_mult, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # ATR (rango verdadero medio), causal
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Retorno acumulado de las últimas imp_n barras (desplazamiento vertical)
    ret_imp = close.pct_change(imp_n)

    # Umbral de caída expresado como retorno (negativo)
    threshold_drop = -rango_mult * atr / close

    # Media de volumen (misma ventana que ATR, reduce parámetros libres)
    vol_avg = volume.rolling(atr_n).mean()

    # Máximo de close en las imp_n barras que preceden a la barra de confirmación (t-1),
    # usado como objetivo de reversión
    max_imp_prior = close.rolling(imp_n).max().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_imp": ret_imp,
            "threshold_drop": threshold_drop,
            "volume": volume,
            "vol_avg": vol_avg,
            "max_imp_prior": max_imp_prior,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, imp_n, rango_mult, vol_mult, hold_max):
    ind = indicators(df, atr_n, imp_n, rango_mult, vol_mult, hold_max)
    close = df["close"]
    volume = df["volume"]

    ret_imp = ind["ret_imp"]
    threshold_drop = ind["threshold_drop"]
    vol_avg = ind["vol_avg"]
    max_imp_prior = ind["max_imp_prior"]

    # Condición en t-1: caída vertical + pico de volumen (todo desplazado 1 barra,
    # así en la fila t solo usamos información ya cerrada de t-1)
    drop_prev = ret_imp.shift(1) < threshold_drop.shift(1)
    spike_prev = volume.shift(1) > (vol_mult * vol_avg.shift(1))

    # Condición en t (barra de confirmación, ya cerrada): la actividad se agotó
    contraction_now = volume < vol_avg

    raw_signal = (drop_prev & spike_prev & contraction_now).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    exit_target = np.nan
    bars_held = 0

    close_vals = close.values
    raw_vals = raw_signal.values
    target_vals = max_imp_prior.values

    for i in range(n):
        if position_open:
            bars_held += 1
            if (not np.isnan(exit_target) and close_vals[i] > exit_target) or bars_held >= hold_max:
                exits.iloc[i] = True
                position_open = False
                exit_target = np.nan
                bars_held = 0
        else:
            if raw_vals[i] and i + 1 < n and not np.isnan(target_vals[i]):
                entries.iloc[i + 1] = True
                position_open = True
                exit_target = target_vals[i]
                bars_held = 0

    return entries, exits