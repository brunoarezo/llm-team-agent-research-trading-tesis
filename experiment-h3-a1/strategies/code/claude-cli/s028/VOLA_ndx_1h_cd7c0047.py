import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (0.3, 1.0, "float"),                # umbral de compresión frente a la mediana
    "lookback_sessions": (30, 90, "int"),    # sesiones usadas para la mediana del rango nocturno
    "sma_period": (20, 80, "int"),           # periodo de la media móvil horaria de tendencia
    "stop_mult": (0.8, 2.0, "float"),        # múltiplo del rango nocturno para el stop intradía
}


def _session_key(index):
    """Etiqueta cada barra con el 'día de sesión' al que pertenece.

    El rango nocturno va de 22:00 GMT (día D-1) a 12:00 GMT (día D), y precede
    a la sesión americana del propio día D (13:00-21:00 GMT). Por eso las
    barras de 22:00-23:00 se etiquetan con el día siguiente."""
    hours = index.hour
    base = index.normalize()
    shifted = base + pd.Timedelta(days=1)
    return np.where(hours >= 22, shifted, base)


def _session_table(df, lookback_sessions, sma_period):
    idx = df.index
    session = _session_key(idx)
    hours = idx.hour

    is_overnight = (hours >= 22) | (hours <= 12)   # 22:00-23:00 (D-1) + 00:00-12:00 (D)
    is_h12 = hours == 12                            # cierre del rango nocturno
    is_h13 = hours == 13                            # barra de entrada
    is_h20 = hours == 20                             # barra de salida objetivo
    is_daytime = (hours >= 13) & (hours < 22)        # respaldo si falta la barra de las 20:00

    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()

    work = pd.DataFrame({
        "session": session,
        "high": df["high"].values,
        "low": df["low"].values,
        "close": df["close"].values,
        "open": df["open"].values,
        "sma": sma.values,
        "ts": idx,
    }, index=idx)

    g_on = work[is_overnight].groupby("session")
    range_abs = g_on["high"].max() - g_on["low"].min()

    h12 = work[is_h12].groupby("session").agg(
        close12=("close", "last"), sma12=("sma", "last"), ts12=("ts", "last")
    )
    h13 = work[is_h13].groupby("session").agg(
        open13=("open", "last"), ts13=("ts", "last")
    )
    h20 = work[is_h20].groupby("session").agg(ts20=("ts", "last"))
    fallback = work[is_daytime].groupby("session").agg(ts_fallback=("ts", "last"))

    table = pd.DataFrame(index=range_abs.index)
    table["range_abs"] = range_abs
    table = table.join(h12).join(h13).join(h20).join(fallback)
    table["range_pct"] = table["range_abs"] / table["close12"]

    min_p = max(5, lookback_sessions // 3)
    table["median_prev"] = (
        table["range_pct"]
        .rolling(lookback_sessions, min_periods=min_p)
        .median()
        .shift(1)  # excluye la sesión actual: solo historia previa
    )
    table["exit_ts"] = table["ts20"].fillna(table["ts_fallback"])
    return table


def indicators(df, c, lookback_sessions, sma_period, stop_mult):
    table = _session_table(df, lookback_sessions, sma_period)

    out = pd.DataFrame(index=df.index)
    out["overnight_range_pct"] = np.nan
    out["median_range_pct_prev"] = np.nan
    out["sma_hourly"] = np.nan
    out["overnight_close"] = np.nan

    valid = table.dropna(subset=["ts12"])
    if not valid.empty:
        ts12 = valid["ts12"]
        out.loc[ts12, "overnight_range_pct"] = valid["range_pct"].values
        out.loc[ts12, "median_range_pct_prev"] = valid["median_prev"].values
        out.loc[ts12, "sma_hourly"] = valid["sma12"].values
        out.loc[ts12, "overnight_close"] = valid["close12"].values
    return out


def generate_signals(df, c, lookback_sessions, sma_period, stop_mult):
    table = _session_table(df, lookback_sessions, sma_period)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond = table.dropna(
        subset=["ts12", "ts13", "median_prev", "sma12", "exit_ts"]
    ).copy()
    if cond.empty:
        return entries, exits

    cond["signal"] = (cond["range_pct"] < c * cond["median_prev"]) & (
        cond["close12"] > cond["sma12"]
    )
    active = cond[cond["signal"]]
    if active.empty:
        return entries, exits

    entries.loc[active["ts13"]] = True

    for _, row in active.iterrows():
        entry_ts = row["ts13"]
        exit_ts = row["exit_ts"]
        entry_price = row["open13"]
        stop_price = entry_price - stop_mult * row["range_abs"]

        window = df.loc[entry_ts:exit_ts]
        hit = window.index[window["low"] <= stop_price]
        if len(hit) > 0:
            exits.loc[hit[0]] = True
        else:
            exits.loc[exit_ts] = True

    return entries, exits