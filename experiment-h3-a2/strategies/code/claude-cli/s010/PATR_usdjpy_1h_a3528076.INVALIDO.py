import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rng_len": (10, 60, "int"),
    "rng_mult": (0.4, 2.2, "float"),
    "atr_len": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _tokyo_session_stats(df, rng_len):
    """
    Calcula, de forma estrictamente causal, las estadisticas del tramo de
    Tokio (barras que cierran entre las 00:00 y las 07:00 UTC, es decir las
    barras etiquetadas con hora 23 del dia anterior y horas 0-6 del dia
    actual, asumiendo que la etiqueta del indice es la hora de APERTURA de
    cada barra).

    El valor finalizado de cada sesion se ancla exactamente en el timestamp
    de la ultima barra del tramo (hora 6, que cierra a las 07:00 UTC) y se
    propaga hacia adelante (ffill). De este modo:
      - En cualquier barra ANTERIOR al cierre del tramo de hoy, el valor
        visible es el de la sesion de Tokio ANTERIOR (no el de la sesion en
        curso, que todavia no esta completa) -> sin fuga de futuro.
      - La mediana de rango usa `shift(1)` sobre la serie de sesiones antes
        de aplicar el rolling, de modo que la sesion evaluada nunca se
        incluye a si misma en su propia mediana de referencia.
    """
    hours = df.index.hour
    tramo_mask = np.isin(hours, [23, 0, 1, 2, 3, 4, 5, 6])

    # Dia de sesion: desplazamos 1h para que la barra de las 23:00 quede
    # agrupada junto con las barras 00:00-06:00 del dia siguiente (mismo
    # tramo de Tokio).
    session_day = pd.Series(df.index + pd.Timedelta(hours=1), index=df.index)
    session_day = session_day.dt.normalize()

    tramo_df = df.loc[tramo_mask, ["high", "low", "close"]].copy()
    tramo_df["session_day"] = session_day.loc[tramo_mask]
    tramo_df["ts"] = tramo_df.index

    grouped = tramo_df.groupby("session_day", sort=True)
    session_high = grouped["high"].max()
    session_low = grouped["low"].min()
    session_first_close = grouped["close"].first()  # cierre de la barra que termina a las 00:00
    session_last_close = grouped["close"].last()    # cierre de la barra que termina a las 07:00
    session_end_time = grouped["ts"].last()          # timestamp de esa ultima barra del tramo

    session_range = session_high - session_low
    session_ret = session_last_close - session_first_close
    # mediana de las ULTIMAS rng_len sesiones, excluyendo la sesion actual
    session_range_median = (
        session_range.shift(1).rolling(rng_len, min_periods=rng_len).median()
    )

    finalized = pd.DataFrame(
        {
            "tokyo_ret": session_ret,
            "tokyo_range": session_range,
            "tokyo_range_median": session_range_median,
            "tokyo_low": session_low,
        }
    )
    # Reancla cada fila de sesion en el timestamp real de su ultima barra
    # (hora 07:00 UTC) y propaga hacia adelante: nunca hacia atras.
    finalized = finalized.set_index(session_end_time.values)
    finalized = finalized.reindex(df.index).ffill()
    return finalized


def indicators(df, rng_len, rng_mult, atr_len, stop_atr):
    finalized = _tokyo_session_stats(df, rng_len)

    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(
        {
            "tokyo_ret": finalized["tokyo_ret"],
            "tokyo_range": finalized["tokyo_range"],
            "tokyo_range_median": finalized["tokyo_range_median"],
            "tokyo_low": finalized["tokyo_low"],
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rng_len, rng_mult, atr_len, stop_atr):
    ind = indicators(df, rng_len, rng_mult, atr_len, stop_atr)

    hour = df.index.hour.to_numpy()
    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()

    tokyo_ret = ind["tokyo_ret"].to_numpy()
    tokyo_range = ind["tokyo_range"].to_numpy()
    tokyo_range_median = ind["tokyo_range_median"].to_numpy()
    tokyo_low = ind["tokyo_low"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_low = np.nan
    entry_atr_val = np.nan

    for i in range(n):
        h = hour[i]
        if not in_position:
            # Entrada solo en la apertura de la barra de las 08:00 UTC,
            # usando exclusivamente datos ya conocidos (tramo de Tokio
            # cerrado a las 07:00 UTC, una hora antes).
            if h == 8:
                cond_ret = tokyo_ret[i] > 0
                med = tokyo_range_median[i]
                cond_range = (not np.isnan(med)) and (tokyo_range[i] < rng_mult * med)
                if cond_ret and cond_range:
                    entries[i] = True
                    in_position = True
                    entry_price = open_[i]
                    entry_low = tokyo_low[i]
                    entry_atr_val = atr[i]
        else:
            c = close[i]
            invalidation = c < entry_low
            adverse_move = entry_price - c
            stop_hit = (not np.isnan(entry_atr_val)) and (
                adverse_move > stop_atr * entry_atr_val
            )
            forced_close = h == 15  # barra que termina a las 16:00 UTC
            if invalidation or stop_hit or forced_close:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits