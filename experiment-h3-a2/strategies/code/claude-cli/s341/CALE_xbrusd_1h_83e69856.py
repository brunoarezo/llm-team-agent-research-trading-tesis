import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (20, 150, "int"),
    "hold_bars": (3, 24, "int"),
    "max_caida": (0.5, 4.0, "float"),
    "dia1": (0, 6, "int"),
    "dia2": (0, 6, "int"),
}


def _prev_session_close_return(df):
    # Retorno de cierre a cierre de la sesion diaria previa, propagado
    # a cada barra horaria sin usar informacion futura.
    daily_close = df["close"].resample("1D").last().ffill()
    daily_ret = daily_close.pct_change()
    # El retorno de "hoy" solo esta disponible una vez cerrado el dia,
    # por lo que lo desplazamos un dia y lo reindexamos hacia adelante
    # (cada barra ve el retorno del ultimo dia ya cerrado).
    daily_ret_shifted = daily_ret.shift(1)
    return daily_ret_shifted.reindex(df.index, method="ffill")


def _daily_ret_rolling_std(df, window=20):
    daily_close = df["close"].resample("1D").last().ffill()
    daily_ret = daily_close.pct_change()
    rolling_std = daily_ret.rolling(window).std()
    rolling_std_shifted = rolling_std.shift(1)
    return rolling_std_shifted.reindex(df.index, method="ffill")


def indicators(df, sma_len, hold_bars, max_caida, dia1, dia2):
    close = df["close"]

    sma = close.rolling(sma_len).mean()
    prev_session_ret = _prev_session_close_return(df)
    daily_std20 = _daily_ret_rolling_std(df, 20)
    caida_umbral = -max_caida * daily_std20

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["prev_session_ret"] = prev_session_ret
    out["daily_std20"] = daily_std20
    out["caida_umbral"] = caida_umbral
    out["above_sma"] = close > sma
    out["estructura_ok"] = prev_session_ret >= caida_umbral
    out["hora"] = df.index.hour
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, sma_len, hold_bars, max_caida, dia1, dia2):
    close = df["close"]
    ind = indicators(df, sma_len, hold_bars, max_caida, dia1, dia2)

    dias = {int(dia1), int(dia2)}
    dow = df.index.dayofweek
    hora = df.index.hour

    # Hora de entrada fija (media semana laboral): la cobertura de
    # refinerias se ajusta tipicamente en el bloque de mitad de sesion.
    hora_entrada = 14

    dia_ok = pd.Series(dow, index=df.index).isin(dias)
    hora_ok = hora == hora_entrada

    entry_cond = (
        dia_ok
        & hora_ok
        & ind["above_sma"].fillna(False)
        & ind["estructura_ok"].fillna(False)
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exit_by_sma = (~ind["above_sma"].fillna(False))

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exits.iloc[target] = True
        # Salida anticipada por ruptura de estructura: desde la barra
        # siguiente a la entrada hasta el limite temporal de salida.
        start = pos + 1
        end = min(pos + hold_bars, n - 1)
        if start <= end:
            window_break = exit_by_sma.iloc[start:end + 1]
            if window_break.any():
                first_break_idx = window_break.idxmax() if window_break.any() else None
                # idxmax sobre booleanos devuelve la primera posicion True
                break_positions = np.flatnonzero(window_break.to_numpy())
                if break_positions.size > 0:
                    exits.iloc[start + break_positions[0]] = True

    return entries, exits