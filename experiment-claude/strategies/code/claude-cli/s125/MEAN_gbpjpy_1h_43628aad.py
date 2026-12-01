import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_min": (0, 6, "int"),
    "z_caida": (0.3, 3.0, "float"),
    "vol_max": (0.3, 0.95, "float"),
    "hora_salida": (6, 14, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _pct_rank_last(x):
    # posicion (percentil) del ultimo valor de la ventana dentro de la propia
    # ventana; la ventana es siempre retrospectiva (rolling), no mira futuro.
    last = x[-1]
    if np.isnan(last):
        return np.nan
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        return np.nan
    return (valid <= last).mean()


def indicators(df, hora_min, z_caida, vol_max, hora_salida, stop_atr):
    close = df["close"]

    # ATR de 24 barras cerradas (Wilder simplificado con media movil simple).
    tr = _true_range(df)
    atr = tr.rolling(24, min_periods=24).mean()

    # dia natural (UTC) al que pertenece cada barra, usado solo para agrupar
    # informacion ya conocida (dias completos anteriores).
    dia = pd.Series(df.index.normalize(), index=df.index)

    # cierre y atr de referencia: los del ULTIMO cierre del dia natural
    # anterior (ese dia ya transcurrio por completo antes de la barra actual).
    last_close_by_day = close.groupby(dia).last()
    last_atr_by_day = atr.groupby(dia).last()
    ref_close_by_day = last_close_by_day.shift(1)
    ref_atr_by_day = last_atr_by_day.shift(1)

    ref_close = dia.map(ref_close_by_day)
    ref_atr = dia.map(ref_atr_by_day)

    # desplazamiento acumulado del tramo asiatico, normalizado por ATR.
    despl = (close - ref_close) / ref_atr

    # percentil del ATR actual dentro de las ultimas 500 barras (filtro de
    # regimen de volatilidad), calculado solo con datos pasados.
    percentil_atr = atr.rolling(500, min_periods=100).apply(_pct_rank_last, raw=True)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ref_close": ref_close,
            "ref_atr": ref_atr,
            "despl": despl,
            "percentil_atr": percentil_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_min, z_caida, vol_max, hora_salida, stop_atr):
    ind = indicators(df, hora_min, z_caida, vol_max, hora_salida, stop_atr)
    despl = ind["despl"]
    percentil_atr = ind["percentil_atr"]
    atr = ind["atr"]

    hour = pd.Series(df.index.hour, index=df.index)
    dia = pd.Series(df.index.normalize(), index=df.index)

    in_asian = (hour >= 0) & (hour <= 7)

    cond = (
        in_asian
        & (hour >= hora_min)
        & (despl <= -z_caida)
        & (percentil_atr <= vol_max)
        & despl.notna()
        & percentil_atr.notna()
    )

    # una sola entrada por dia natural: solo la primera barra del dia que
    # cumple la condicion.
    cond_cumsum = cond.groupby(dia).cumsum()
    entries = cond & (cond_cumsum == 1)

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    atr_vals = atr.to_numpy()
    hour_vals = hour.to_numpy()
    n = len(df)

    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        entry_price = close_vals[pos]
        entry_atr = atr_vals[pos]
        if np.isnan(entry_atr):
            stop_price = -np.inf
        else:
            stop_price = entry_price - stop_atr * entry_atr

        exit_pos = None
        for j in range(pos + 1, n):
            if hour_vals[j] >= hora_salida:
                exit_pos = j
                break
            if close_vals[j] <= stop_price:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits