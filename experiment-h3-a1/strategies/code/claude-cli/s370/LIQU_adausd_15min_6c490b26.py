import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 8, "int"),
    "ancho_horas": (2, 8, "int"),
    "pct_bajo": (10.0, 40.0, "float"),
    "n_lookback": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _franja_mask(index, hora_inicio, ancho_horas):
    hora = index.hour
    inicio = hora_inicio % 24
    fin = (hora_inicio + ancho_horas) % 24
    if inicio < fin:
        return (hora >= inicio) & (hora < fin)
    else:
        # ventana que cruza medianoche
        return (hora >= inicio) | (hora < fin)


def indicators(df, hora_inicio, ancho_horas, pct_bajo, n_lookback, hold_bars):
    close = df["close"]
    volume = df["volume"]

    en_franja = pd.Series(
        _franja_mask(df.index, hora_inicio, ancho_horas), index=df.index
    )

    ret_barra = close.pct_change()

    # Volumen de tics solo dentro de la franja horaria; fuera de ella se deja NaN
    # para que el rolling-percentile se calcule únicamente sobre barras de la
    # MISMA franja en días previos (no mezcla horas fuera de ventana).
    vol_en_franja = volume.where(en_franja)

    # Percentil del volumen actual respecto a las n_lookback barras previas
    # de la misma franja horaria (sin incluir la barra actual, solo pasado).
    def _rolling_rank_pct(s, window):
        out = np.full(len(s), np.nan)
        vals = s.values
        for i in range(len(vals)):
            if np.isnan(vals[i]):
                continue
            start = max(0, i - window)
            hist = vals[start:i]
            hist = hist[~np.isnan(hist)]
            if len(hist) < max(5, window // 4):
                continue
            rank = np.sum(hist <= vals[i]) / len(hist) * 100.0
            out[i] = rank
        return pd.Series(out, index=s.index)

    vol_rank_pct = _rolling_rank_pct(vol_en_franja, n_lookback)

    # Rango medio de la barra dentro de la franja horaria, calculado con
    # histórico pasado únicamente (rolling, sin centrar).
    rango_barra = (df["high"] - df["low"]) / close.shift(1)
    rango_en_franja = rango_barra.where(en_franja)
    rango_medio_franja = rango_en_franja.rolling(
        window=n_lookback, min_periods=max(5, n_lookback // 4)
    ).mean()
    rango_medio_franja = rango_medio_franja.shift(1)  # evita usar la barra actual

    out = pd.DataFrame(index=df.index)
    out["en_franja"] = en_franja.astype(float)
    out["ret_barra"] = ret_barra
    out["vol_rank_pct"] = vol_rank_pct
    out["rango_medio_franja"] = rango_medio_franja
    return out


def generate_signals(df, hora_inicio, ancho_horas, pct_bajo, n_lookback, hold_bars):
    ind = indicators(df, hora_inicio, ancho_horas, pct_bajo, n_lookback, hold_bars)
    close = df["close"]
    n = len(df)

    en_franja = ind["en_franja"] > 0.5
    ret_barra = ind["ret_barra"]
    vol_rank_pct = ind["vol_rank_pct"]
    rango_medio_franja = ind["rango_medio_franja"]

    cond_entrada = (
        en_franja
        & (vol_rank_pct < pct_bajo)
        & (ret_barra < 0)
        & vol_rank_pct.notna()
        & rango_medio_franja.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    cond_vals = cond_entrada.values
    rango_vals = rango_medio_franja.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            ret_acum = (close_vals[i] / entry_price) - 1.0
            rango_ref = rango_vals[entry_idx]
            take_profit = (
                not np.isnan(rango_ref) and ret_acum > 2.0 * rango_ref
            )
            tiempo_cumplido = (i - entry_idx) >= hold_bars

            if take_profit or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits