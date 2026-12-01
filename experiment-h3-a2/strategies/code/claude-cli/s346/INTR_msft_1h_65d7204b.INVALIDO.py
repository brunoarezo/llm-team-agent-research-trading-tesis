import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_entrada": (0, 5, "int"),          # posicion de barra dentro de la sesion (0..6) donde se evalua la entrada
    "ret_umbral": (0.0005, 0.02, "float"),  # caida minima acumulada desde la apertura de sesion para considerar "sesion debil"
    "vol_mult": (1.0, 2.5, "float"),     # multiplo de la mediana de volumen (misma posicion, ultimas 20 sesiones)
    "atr_mult": (0.5, 3.0, "float"),     # multiplo del ATR para el stop de salida anticipada
    "atr_period": (5, 30, "int"),        # periodo del ATR usado en el stop
}

_SESSION_BARS = 7          # barras de 1h por sesion regular (ancla estructural, no horaria)
_VOL_LOOKBACK = 20         # sesiones usadas para la mediana de volumen por posicion de barra


def _session_structure(df):
    """Fecha de sesion (normalizada) e indice de barra dentro de la sesion (0..n-1), causal."""
    session_date = pd.Series(df.index.normalize(), index=df.index)
    bar_k = session_date.groupby(session_date).cumcount()
    return session_date, bar_k


def _vol_median_by_k(df, session_date, bar_k):
    """Mediana movil (causal) del volumen para cada posicion k, usando solo sesiones pasadas."""
    tmp = pd.DataFrame({
        "_date": session_date.values,
        "_k": bar_k.values,
        "volume": df["volume"].values,
    }, index=df.index)

    pivot = tmp.pivot_table(index="_date", columns="_k", values="volume", aggfunc="first")
    pivot = pivot.sort_index()
    # mediana de las ultimas _VOL_LOOKBACK sesiones, excluyendo la sesion actual (shift(1))
    med_pivot = pivot.rolling(_VOL_LOOKBACK, min_periods=5).median().shift(1)

    med_long = med_pivot.stack(dropna=False)
    med_long.index.names = ["_date", "_k"]
    med_long = med_long.rename("vol_median_k")

    joined = tmp.join(med_long, on=["_date", "_k"])
    return joined["vol_median_k"]


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=max(2, atr_period // 2)).mean()


def _build(df, k_entrada, ret_umbral, vol_mult, atr_mult, atr_period):
    session_date, bar_k = _session_structure(df)

    session_open = df["open"].groupby(session_date).transform("first")
    cum_ret = df["close"] / session_open - 1.0

    vol_median_k = _vol_median_by_k(df, session_date, bar_k)
    vol_ratio = df["volume"] / vol_median_k

    atr = _atr(df, atr_period)

    entries = (
        (bar_k == k_entrada)
        & (cum_ret < -ret_umbral)
        & vol_median_k.notna()
        & (df["volume"] > vol_mult * vol_median_k)
    )

    # Precio/altura de la barra de entrada, propagada (ffill) dentro de la misma sesion
    entry_high_raw = pd.Series(np.where(entries, df["high"], np.nan), index=df.index)
    entry_high_ff = entry_high_raw.groupby(session_date).ffill()

    stop_level = entry_high_ff + atr_mult * atr
    stop_exit = entry_high_ff.notna() & (df["close"] > stop_level)

    last_bar_exit = bar_k == (_SESSION_BARS - 1)

    exits = last_bar_exit | stop_exit

    diag = pd.DataFrame({
        "bar_k": bar_k.astype(float),
        "cum_ret": cum_ret,
        "vol_median_k": vol_median_k,
        "vol_ratio": vol_ratio,
        "atr": atr,
        "entry_high_ff": entry_high_ff,
        "stop_level": stop_level,
    }, index=df.index)

    return diag, entries.fillna(False), exits.fillna(False)


def indicators(df, k_entrada, ret_umbral, vol_mult, atr_mult, atr_period):
    diag, _, _ = _build(df, k_entrada, ret_umbral, vol_mult, atr_mult, atr_period)
    return diag


def generate_signals(df, k_entrada, ret_umbral, vol_mult, atr_mult, atr_period):
    _, entries, exits = _build(df, k_entrada, ret_umbral, vol_mult, atr_mult, atr_period)
    return entries, exits