import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (0, 11, "int"),
    "hora_cierre": (12, 23, "int"),
    "pct_dia": (5.0, 30.0, "float"),
    "dia_n": (10, 90, "int"),
}


def _dia_returns(df, hora_apertura, hora_cierre, dia_n, pct_dia):
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    tmp = pd.DataFrame(
        {"day": day, "hour": hour, "close": df["close"].values},
        index=idx,
    )

    open_price = tmp[tmp["hour"] == hora_apertura].groupby("day")["close"].first()
    close_price = tmp[tmp["hour"] == hora_cierre].groupby("day")["close"].first()

    d_por_dia = (np.log(close_price) - np.log(open_price)).dropna()
    d_por_dia = d_por_dia.sort_index()

    umbral_por_dia = (
        d_por_dia.shift(1)
        .rolling(window=dia_n, min_periods=dia_n)
        .quantile(pct_dia / 100.0)
    )

    is_cierre_bar = tmp["hour"] == hora_cierre
    is_apertura_bar = tmp["hour"] == hora_apertura

    dias_en_cierre = pd.Series(day, index=idx)[is_cierre_bar]

    d_bar = pd.Series(np.nan, index=idx)
    umbral_bar = pd.Series(np.nan, index=idx)

    d_bar.loc[is_cierre_bar] = d_por_dia.reindex(dias_en_cierre.values).values
    umbral_bar.loc[is_cierre_bar] = umbral_por_dia.reindex(dias_en_cierre.values).values

    dif_bar = d_bar - umbral_bar

    return d_bar, umbral_bar, dif_bar, is_cierre_bar, is_apertura_bar


def indicators(df, hora_apertura, hora_cierre, pct_dia, dia_n):
    d_bar, umbral_bar, dif_bar, is_cierre_bar, is_apertura_bar = _dia_returns(
        df, hora_apertura, hora_cierre, dia_n, pct_dia
    )

    out = pd.DataFrame(index=df.index)
    out["d_diurno"] = d_bar
    out["umbral_pct_dia"] = umbral_bar
    out["dif_umbral"] = dif_bar
    out["es_barra_cierre"] = is_cierre_bar.astype(float)
    out["es_barra_apertura"] = is_apertura_bar.astype(float)
    return out


def generate_signals(df, hora_apertura, hora_cierre, pct_dia, dia_n):
    d_bar, umbral_bar, dif_bar, is_cierre_bar, is_apertura_bar = _dia_returns(
        df, hora_apertura, hora_cierre, dia_n, pct_dia
    )

    condicion = dif_bar.notna() & (dif_bar >= 0)
    entries = (is_cierre_bar & condicion).fillna(False)
    exits = is_apertura_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits