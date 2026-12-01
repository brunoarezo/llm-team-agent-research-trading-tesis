import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_rollover": (17, 23, "int"),
    "umbral_desp": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 32, "int"),
}


def indicators(df, hora_rollover, umbral_desp, atr_n, rango_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range / ATR sobre barras "normales" (se referencia siempre con
    # datos hasta la barra actual, nunca futuros).
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Rango propio de cada barra y mediana móvil de rango sobre las últimas
    # 20 barras (referencia de "quietud" normal).
    rango = high - low
    rango_mediana_20 = rango.rolling(window=20, min_periods=20).median()

    # La ventana de rollover son las 4 barras de 15min que cubren la hora
    # hora_rollover:00 - (hora_rollover+1):00 UTC. La barra que "termina" la
    # ventana es la que empieza en el minuto 45 de esa hora.
    idx = df.index
    is_ventana_fin = (idx.hour == hora_rollover) & (idx.minute == 45)
    is_ventana_fin = pd.Series(is_ventana_fin, index=df.index)

    # Rango efectivo de la ventana completa (máximo high / mínimo low de las
    # 4 barras que terminan en la barra actual): solo tiene sentido leerlo en
    # las barras marcadas por is_ventana_fin, pero se calcula para toda la
    # serie sin usar información futura (rolling hacia atrás).
    rango_ventana_4 = high.rolling(window=4, min_periods=4).max() - low.rolling(
        window=4, min_periods=4
    ).min()

    # Referencia previa a la ventana: cierre y ATR de 4 barras atrás (la
    # barra justo antes de que empezara la ventana de rollover).
    close_prev_ventana = close.shift(4)
    atr_ref = atr.shift(4)

    atr_ref_safe = atr_ref.replace(0.0, np.nan)
    desp = (close - close_prev_ventana) / atr_ref_safe

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["rango_mediana_20"] = rango_mediana_20
    out["rango_ventana_4"] = rango_ventana_4
    out["close_prev_ventana"] = close_prev_ventana
    out["atr_ref"] = atr_ref
    out["desp"] = desp
    out["is_ventana_fin"] = is_ventana_fin.astype(float)

    return out


def generate_signals(df, hora_rollover, umbral_desp, atr_n, rango_mult, hold_bars):
    ind = indicators(df, hora_rollover, umbral_desp, atr_n, rango_mult, hold_bars)

    is_ventana_fin = ind["is_ventana_fin"].astype(bool)
    desp = ind["desp"]
    rango_ventana_4 = ind["rango_ventana_4"]
    rango_mediana_20 = ind["rango_mediana_20"]
    close_prev_ventana = ind["close_prev_ventana"]

    cond = (
        is_ventana_fin
        & (desp < -umbral_desp)
        & (rango_ventana_4 >= rango_mult * rango_mediana_20)
    )
    cond = cond.fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    cond_vals = cond.to_numpy()
    target_vals = close_prev_ventana.to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_i = -1
    target = np.nan

    for i in range(n):
        if in_pos:
            recovered = (not np.isnan(target)) and close_vals[i] >= target
            timed_out = (i - entry_i) >= hold_bars
            if recovered or timed_out:
                exits.iat[i] = True
                in_pos = False

        if (not in_pos) and cond_vals[i] and not np.isnan(target_vals[i]):
            entries.iat[i] = True
            in_pos = True
            entry_i = i
            target = target_vals[i]

    return entries, exits