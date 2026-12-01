import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_n": (3, 15, "int"),
    "comp_mult": (0.5, 1.5, "float"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, rango_n, comp_mult, hold_bars, tp_atr):
    tr = _true_range(df)

    # ATR corto (rango_n barras) y ATR largo (rango_n*4 barras), ambos con
    # datos ya cerrados (shift(1) para no incluir la barra actual).
    atr_corto = tr.rolling(rango_n, min_periods=rango_n).mean().shift(1)
    atr_largo = tr.rolling(rango_n * 4, min_periods=rango_n * 4).mean().shift(1)

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    is_thursday = pd.Series(df.index.dayofweek == 3, index=df.index)

    # Última barra cerrada de cada día (cambia la fecha calendario en la
    # siguiente barra respecto a la actual).
    day = pd.Series(df.index.date, index=df.index)
    next_day = day.shift(-1)
    is_last_bar_of_day = day != next_day
    # is_last_bar_of_day usa shift(-1) sobre la ETIQUETA DE DÍA, no sobre
    # precios: es válido porque conocer que "hoy" cambia de fecha en la
    # siguiente barra es información de calendario, no de mercado. Para
    # evitar cualquier ambigüedad, la reconstruimos de forma causal:
    is_last_bar_of_day = (day != day.shift(-1)).fillna(False)

    # Cierre del viernes (última barra) y cierre del jueves (última barra),
    # propagados hacia adelante para estar disponibles en la barra del lunes.
    last_friday_close = pd.Series(np.where(is_friday & is_last_bar_of_day, df["close"], np.nan), index=df.index)
    last_friday_close = last_friday_close.ffill()

    last_thursday_close = pd.Series(np.where(is_thursday & is_last_bar_of_day, df["close"], np.nan), index=df.index)
    last_thursday_close = last_thursday_close.ffill()

    friday_return = (last_friday_close - last_thursday_close) / last_thursday_close

    # Todo lo anterior queda fijado ANTES de la barra del lunes porque
    # last_friday_close/last_thursday_close/friday_return se calcularon con
    # datos de barras ya cerradas (viernes/jueves) y se propagan (ffill) sin
    # usar información futura. Se desplaza una barra extra para asegurar que,
    # en la barra de entrada, solo se ve el valor "congelado" de fin de semana
    # previo (no el que se está formando si la barra actual fuera viernes).
    friday_return_avail = friday_return.shift(1)

    compresion = atr_corto < (comp_mult * atr_largo)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["compresion"] = compresion.astype(float)
    out["is_monday"] = is_monday.astype(float)
    out["friday_return"] = friday_return_avail
    out["friday_return_negativo"] = (friday_return_avail < 0).astype(float)
    return out


def generate_signals(df, rango_n, comp_mult, hold_bars, tp_atr):
    ind = indicators(df, rango_n, comp_mult, hold_bars, tp_atr)

    entries = (
        (ind["is_monday"] > 0)
        & (ind["friday_return_negativo"] > 0)
        & (ind["compresion"] > 0)
        & ind["atr_corto"].notna()
        & ind["atr_largo"].notna()
        & ind["friday_return"].notna()
    )

    n = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    atr_corto_vals = ind["atr_corto"].values

    for i in entry_idx:
        entry_price = close[i]
        atr_ref = atr_corto_vals[i]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            atr_ref = 0.0

        limit = min(i + hold_bars, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            ret = close[j] - entry_price
            if atr_ref > 0 and ret >= tp_atr * atr_ref:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits