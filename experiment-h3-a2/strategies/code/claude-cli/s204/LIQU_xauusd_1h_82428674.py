import pandas as pd
import numpy as np

# --- Constantes fijas del mecanismo (no son parámetros libres porque no
# expresan una dimensión adicional de la tesis: son elecciones de
# implementación estándar) ---
ATR_N = 14        # ventana del ATR
HOLD_BARS = 8      # barras máximas en el trade (~un día en 1h)
SL_MULT = 1.2      # múltiplo de ATR para el stop de invalidación

PARAM_SPACE = {
    "tr_ratio": (0.3, 0.9, "float"),    # contracción del rango verdadero exigida
    "drop_n": (2, 10, "int"),           # barras de la caída previa que deja inventario
    "drop_mult": (0.5, 3.0, "float"),   # magnitud mínima de esa caída, en unidades de ATR/close
    "trend_n": (200, 600, "int"),       # media larga que define el régimen de acumulación
    "tp_mult": (0.5, 2.5, "float"),     # objetivo de reversión, en múltiplos de ATR
}


def _true_range(df):
    close_prev = df["close"].shift(1)
    high_low = df["high"] - df["low"]
    high_close_prev = (df["high"] - close_prev).abs()
    low_close_prev = (df["low"] - close_prev).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return tr


def indicators(df, tr_ratio, drop_n, drop_mult, trend_n, tp_mult):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(ATR_N, min_periods=ATR_N).mean()
    tr_prev = tr.shift(1)

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()

    # retorno acumulado de las últimas drop_n barras (usa solo pasado: close[t] vs close[t-drop_n])
    cum_ret = close.pct_change(drop_n)

    # umbral de caída exigido, en unidades de retorno (ATR normalizado por precio)
    drop_threshold = -drop_mult * (atr / close)

    # ratio de contracción del rango verdadero respecto a la barra anterior
    tr_contraction = tr / tr_prev

    # nivel de take-profit potencial si se entrara en esta barra (informativo, continuo)
    tp_level = df["high"] + tp_mult * atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["trend_sma"] = trend_sma
    out["cum_ret"] = cum_ret
    out["drop_threshold"] = drop_threshold
    out["tr_contraction"] = tr_contraction
    out["tp_level"] = tp_level
    return out


def generate_signals(df, tr_ratio, drop_n, drop_mult, trend_n, tp_mult):
    ind = indicators(df, tr_ratio, drop_n, drop_mult, trend_n, tp_mult)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)
    tr = ind["tr"]
    tr_prev = tr.shift(1)
    atr = ind["atr"]
    trend_sma = ind["trend_sma"]
    cum_ret = ind["cum_ret"]

    cond1 = close < close_prev                                   # sigue habiendo presión vendedora
    cond2 = tr < (tr_ratio * tr_prev)                             # rango colapsa: oferta sin munición
    cond3 = cum_ret < (-drop_mult * (atr / close))                # caída previa real que dejó inventario
    cond4 = close > trend_sma                                     # régimen estructural de acumulación

    entries_raw = (cond1 & cond2 & cond3 & cond4).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            c = close_vals[i]
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(entry_atr):
                if c > entry_high + tp_mult * entry_atr:
                    exit_now = True  # (a) reversión pagó la prima
                elif c < entry_low - SL_MULT * entry_atr:
                    exit_now = True  # (c) no era agotamiento: continuación informada

            if not exit_now and bars_held >= HOLD_BARS:
                exit_now = True      # (b) la prima se cobra rápido o no existe

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
        else:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits