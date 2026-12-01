import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (2, 6, "int"),
    "pct_cierre": (0.5, 0.9, "float"),
    "vol_win": (10, 60, "int"),
    "min_momentum": (0.0, 0.02, "float"),
}


def _session_id(df):
    return df.index.normalize()


def _bar_ordinal(df):
    sess = _session_id(df)
    return df.groupby(sess).cumcount()


def indicators(df, barra_entrada, pct_cierre, vol_win, min_momentum):
    sess = _session_id(df)
    bar_ord = _bar_ordinal(df)

    open_sesion = df.groupby(sess)["open"].transform("first")

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    pos_en_rango = (df["close"] - df["low"]) / rng
    pos_en_rango = pos_en_rango.fillna(0.0)

    momentum = (df["close"] - open_sesion) / open_sesion

    is_target_bar = (bar_ord == barra_entrada)

    vol_mediana_hist = pd.Series(index=df.index, dtype=float)
    tmp = pd.DataFrame({"sess": sess, "bar_ord": bar_ord, "volume": df["volume"]})
    for ordv, grp in tmp.groupby("bar_ord"):
        serie = grp["volume"]
        med = serie.shift(1).rolling(window=vol_win, min_periods=1).median()
        vol_mediana_hist.loc[grp.index] = med.values

    out = pd.DataFrame(index=df.index)
    out["open_sesion"] = open_sesion
    out["bar_ord"] = bar_ord
    out["pos_en_rango"] = pos_en_rango
    out["momentum"] = momentum
    out["is_target_bar"] = is_target_bar.astype(float)
    out["vol_mediana_hist"] = vol_mediana_hist
    out["volume"] = df["volume"]
    return out


def generate_signals(df, barra_entrada, pct_cierre, vol_win, min_momentum):
    ind = indicators(df, barra_entrada, pct_cierre, vol_win, min_momentum)
    sess = _session_id(df)

    cond_barra = ind["is_target_bar"] > 0.5
    cond_direccion = ind["momentum"] > min_momentum
    cond_rango = ind["pos_en_rango"] >= pct_cierre
    cond_volumen = ind["volume"] > ind["vol_mediana_hist"]

    entries = cond_barra & cond_direccion & cond_rango & cond_volumen
    entries = entries.fillna(False)

    es_ultima_barra_sesion = ~sess.to_series(index=df.index).eq(
        sess.to_series(index=df.index).shift(-0)
    )
    last_idx_por_sesion = df.groupby(sess).apply(lambda g: g.index[-1])
    ultima_barra_mask = pd.Series(False, index=df.index)
    ultima_barra_mask.loc[last_idx_por_sesion.values] = True

    exits = ultima_barra_mask

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits