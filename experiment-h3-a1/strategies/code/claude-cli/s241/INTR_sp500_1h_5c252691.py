import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 21, "int"),
    "caida_k": (0.3, 2.0, "float"),
    "atr_n": (7, 30, "int"),
    "n_tendencia": (50, 300, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_open_price(df, hora_entrada):
    # Apertura de la sesión de efectivo de EE. UU.: primera barra del día
    # cuya hora sea >= hora_entrada - 7 (aprox. 13:30 UTC, apertura NYSE),
    # aproximado aquí como la primera barra de cada día natural cuyo índice
    # horario cae en el bloque de sesión americana (>= 13 UTC) usando el
    # primer valor observado de ese día a partir de esa hora.
    hours = df.index.hour
    day = df.index.date
    is_session = hours >= max(hora_entrada - 7, 0)
    open_col = df["open"].where(is_session)
    session_open = (
        pd.Series(open_col.values, index=pd.MultiIndex.from_arrays([day, df.index]))
        .groupby(level=0)
        .transform(lambda s: s.ffill())
    )
    session_open.index = df.index
    return session_open


def indicators(df, hora_entrada, caida_k, atr_n, n_tendencia, hold_bars):
    out = pd.DataFrame(index=df.index)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    session_open = _session_open_price(df, hora_entrada)
    session_ret = (df["close"] - session_open) / session_open

    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    out["atr"] = atr
    out["session_open"] = session_open
    out["session_return"] = session_ret
    out["session_return_atr_units"] = session_ret * df["close"] / atr.replace(0, np.nan)
    out["sma_tendencia"] = sma_tendencia
    out["hora"] = df.index.hour
    out["is_hora_entrada"] = (out["hora"] == hora_entrada).astype(int)

    return out


def generate_signals(df, hora_entrada, caida_k, atr_n, n_tendencia, hold_bars):
    ind = indicators(df, hora_entrada, caida_k, atr_n, n_tendencia, hold_bars)

    hora = df.index.hour
    es_barra_cierre = hora == hora_entrada

    caida_umbral = -caida_k * ind["atr"] / df["close"].where(df["close"] != 0)
    sesion_bajista_relevante = ind["session_return"] < caida_umbral

    regimen_alcista = df["close"] > ind["sma_tendencia"]

    datos_validos = ind["atr"].notna() & ind["sma_tendencia"].notna() & ind["session_return"].notna()

    entries = es_barra_cierre & sesion_bajista_relevante & regimen_alcista & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits[j] = True
    exits = pd.Series(exits, index=df.index)

    return entries, exits