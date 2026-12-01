import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Continuación del desbalance de la apertura en efectivo del GDAXI en 1h
#
# Nota de diseño: la idea original sugería un parámetro `hora_apertura`
# (6/7/8 UTC) para ubicar la barra de la subasta de apertura, pero eso
# llevaría a 6 parámetros libres y el contrato permite como máximo 5.
# Como gdaxi es el índice de contado (no un CFD 24h), los proveedores de
# datos solo publican barras durante el horario de la bolsa de Fráncfort;
# por lo tanto la PRIMERA barra de cada día calendario en los datos YA ES
# la barra de la subasta de apertura, sin necesidad de fijar la hora a
# mano (y sin verse afectada por el cambio CET/CEST). Esto deja los 5
# parámetros económicamente relevantes: pre_n, rango_max_pct, margen_pct,
# vol_mult y hold_barras.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "pre_n": (3, 15, "int"),
    "rango_max_pct": (0.001, 0.02, "float"),
    "margen_pct": (0.0, 0.004, "float"),
    "vol_mult": (0.5, 2.5, "float"),
    "hold_barras": (1, 10, "int"),
}


def _open_mask(df):
    # Primera barra de cada día calendario = barra de la subasta de apertura.
    day = pd.Series(df.index.date, index=df.index)
    prev_day = day.shift(1)
    return (day != prev_day).fillna(True)


def indicators(df, pre_n, rango_max_pct, margen_pct, vol_mult, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    open_mask = _open_mask(df)

    # (1) rango previo: máximo/mínimo de las pre_n barras inmediatamente
    # anteriores a la barra actual (sin incluirla) -> shift(1) evita toda
    # fuga de información futura.
    rango_high = high.rolling(pre_n).max().shift(1)
    rango_low = low.rolling(pre_n).min().shift(1)
    ref_price = close.shift(1)

    rango_width_pct = (rango_high - rango_low) / ref_price

    # (3) participación: volumen de la barra de apertura vs. mediana de
    # las últimas 20 barras de apertura (solo usando apertura previas).
    open_vols = volume.where(open_mask).dropna()
    vol_med_open = open_vols.shift(1).rolling(20, min_periods=5).median()
    vol_med_full = vol_med_open.reindex(df.index, method="ffill")

    vol_ratio = volume / vol_med_full

    # (4) desbalance al alza: cuánto supera el close de la barra de
    # apertura al máximo del rango previo, en fracción del precio.
    breakout_margin = (close - rango_high) / ref_price

    out = pd.DataFrame(
        {
            "rango_high": rango_high,
            "rango_low": rango_low,
            "rango_width_pct": rango_width_pct,
            "vol_med_open": vol_med_full,
            "vol_ratio": vol_ratio,
            "breakout_margin": breakout_margin,
            "open_mask": open_mask.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, pre_n, rango_max_pct, margen_pct, vol_mult, hold_barras):
    ind = indicators(df, pre_n, rango_max_pct, margen_pct, vol_mult, hold_barras)

    open_mask = ind["open_mask"].astype(bool)
    narrow = ind["rango_width_pct"] < rango_max_pct
    vol_ok = ind["vol_ratio"] > vol_mult
    breakout = ind["breakout_margin"] > margen_pct

    entries = (open_mask & narrow & vol_ok & breakout).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    if entries.any():
        dates = np.asarray(df.index.date)
        close_vals = df["close"].to_numpy()
        rango_high_vals = ind["rango_high"].to_numpy()
        entry_positions = np.flatnonzero(entries.to_numpy())

        for pos in entry_positions:
            day = dates[pos]
            # última barra del mismo día hábil
            end_of_day = pos
            j = pos
            while j + 1 < n and dates[j + 1] == day:
                j += 1
                end_of_day = j

            if end_of_day > pos:
                target = min(pos + hold_barras, end_of_day)
            else:
                # la entrada ya era la última barra del día: no hay
                # recorrido intradía posterior, se liquida en esa misma barra.
                target = pos

            exit_pos = target
            ref_high = rango_high_vals[pos]

            # salida anticipada si el close vuelve por debajo del máximo
            # del rango previo (la ruptura se revela como ruido)
            for k in range(pos + 1, target + 1):
                if close_vals[k] < ref_high:
                    exit_pos = k
                    break

            exits.iloc[exit_pos] = True

    return entries, exits