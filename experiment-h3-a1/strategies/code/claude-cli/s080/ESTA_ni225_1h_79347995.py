import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),
    "hora_cierre": (13, 17, "int"),
    "vol_n": (20, 120, "int"),
    "pct_min": (0.10, 0.45, "float"),
    "pct_max": (0.55, 0.90, "float"),
}


def _pct_rank_last(window):
    if len(window) < 2:
        return np.nan
    last = window[-1]
    return (window <= last).sum() / len(window)


def indicators(df, hora_apertura, hora_cierre, vol_n, pct_min, pct_max):
    close = df["close"]
    hours = df.index.hour
    day = df.index.normalize()

    # Retorno horario y máscara de sesión de contado del día.
    ret = close.pct_change()
    in_session = pd.Series((hours >= hora_apertura) & (hours <= hora_cierre), index=df.index)
    ret_session = ret.where(in_session)

    # Desviación típica EXPANDING dentro de cada día: en cada barra usa solo
    # los retornos de sesión ya observados ese mismo día (causal, sin fuga).
    vol_sesion = ret_session.groupby(day).transform(lambda s: s.expanding(min_periods=2).std())

    # Valor de vol finalizado en la barra de cierre de cada día (ya no cambia
    # tras esa barra: solo usa datos hasta ese instante).
    is_close_bar = pd.Series(hours == hora_cierre, index=df.index)
    close_bar_vol = vol_sesion[is_close_bar].dropna()

    # Rango percentil causal: para cada barra de cierre, compara su vol contra
    # la ventana de las últimas vol_n barras de cierre (incluida ella misma),
    # sin usar ningún día posterior.
    pct_rank_close = close_bar_vol.rolling(window=vol_n, min_periods=vol_n).apply(
        _pct_rank_last, raw=True
    )

    # Se traslada al índice completo con ffill: el valor solo se propaga hacia
    # adelante desde el instante en que quedó determinado (nunca hacia atrás).
    pct_rank_vol = pct_rank_close.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["in_session"] = in_session.astype(float)
    out["vol_sesion"] = vol_sesion
    out["pct_rank_vol"] = pct_rank_vol
    return out


def generate_signals(df, hora_apertura, hora_cierre, vol_n, pct_min, pct_max):
    ind = indicators(df, hora_apertura, hora_cierre, vol_n, pct_min, pct_max)
    hours = df.index.hour
    day = df.index.normalize()

    lower = min(pct_min, pct_max)
    upper = max(pct_min, pct_max)

    is_close_bar = pd.Series(hours == hora_cierre, index=df.index)
    banda_ok = ind["pct_rank_vol"].between(lower, upper)
    entries = (is_close_bar & banda_ok).fillna(False)

    is_open_or_later = pd.Series(hours >= hora_apertura, index=df.index)
    first_open_bar = is_open_or_later & (
        is_open_or_later.astype(int).groupby(day).cumsum() == 1
    )
    exits = first_open_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits