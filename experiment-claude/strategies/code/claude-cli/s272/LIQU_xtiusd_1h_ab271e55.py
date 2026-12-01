import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.8, 3.0, "float"),
    "pct_tics": (0.70, 0.97, "float"),
    "mecha_frac": (0.3, 0.8, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, n_caida, atr_n, k_atr, pct_tics, mecha_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_n)

    ret_n = close - close.shift(n_caida)
    atr_umbral = -k_atr * atr

    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango_barra
    pos_cierre = pos_cierre.fillna(0.0)

    vol_percentil = volume.rolling(250, min_periods=50).quantile(pct_tics)

    caida_ok = (ret_n < atr_umbral).astype(float)
    tics_ok = (volume > vol_percentil).astype(float)
    mecha_ok = (pos_cierre >= mecha_frac).astype(float)

    out = pd.DataFrame({
        "atr": atr,
        "ret_n": ret_n,
        "atr_umbral": atr_umbral,
        "pos_cierre": pos_cierre,
        "vol_percentil": vol_percentil,
        "caida_ok": caida_ok,
        "tics_ok": tics_ok,
        "mecha_ok": mecha_ok,
    }, index=df.index)

    return out


def generate_signals(df, n_caida, atr_n, k_atr, pct_tics, mecha_frac):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_caida, atr_n, k_atr, pct_tics, mecha_frac)

    condicion = (
        (ind["ret_n"] < ind["atr_umbral"])
        & (df["volume"] > ind["vol_percentil"])
        & (ind["pos_cierre"] >= mecha_frac)
    )

    valido = ind["atr"].notna() & ind["vol_percentil"].notna()
    entries = (condicion & valido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    tramo_vals = (-ind["ret_n"]).to_numpy()  # magnitud de la caida (positiva)

    hold_max = max(int(n_caida * 3), 6)
    rec_frac = 0.5

    en_posicion = False
    barra_entrada = -1

    for t in range(n):
        if not en_posicion and entries.iat[t]:
            en_posicion = True
            barra_entrada = t
            precio_entrada = close_vals[t]
            tramo = tramo_vals[t]
            if not np.isfinite(tramo) or tramo <= 0:
                tramo = 0.0
            objetivo_recuperacion = precio_entrada + rec_frac * tramo
            atr_entrada = atr_vals[t]
            if not np.isfinite(atr_entrada):
                atr_entrada = 0.0
            stop_nivel = low_vals[t] - 0.5 * atr_entrada
            continue

        if en_posicion:
            salir = False
            if close_vals[t] >= objetivo_recuperacion:
                salir = True
            elif (t - barra_entrada) >= hold_max:
                salir = True
            elif close_vals[t] < stop_nivel:
                salir = True

            if salir:
                exits.iat[t] = True
                en_posicion = False

    return entries, exits