import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "desv_n": (10, 80, "int"),
    "vol_n": (10, 80, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "rev_frac": (0.2, 0.8, "float"),
    "hold_max": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, desv_n, vol_n, z_entrada, rev_frac, hold_max):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    d = ret_a - ret_b

    desv_d = d.rolling(desv_n, min_periods=desv_n).std(ddof=0)
    zd = d / desv_d.replace(0.0, np.nan)

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)

    med_tr_a = tr_a.rolling(vol_n, min_periods=vol_n).median()
    med_tr_b = tr_b.rolling(vol_n, min_periods=vol_n).median()

    vol_ok = (tr_a > med_tr_a) & (tr_b > med_tr_b)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["desv_d"] = desv_d
    out["zd"] = zd
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["med_tr_a"] = med_tr_a
    out["med_tr_b"] = med_tr_b
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, desv_n, vol_n, z_entrada, rev_frac, hold_max):
    ind = indicators(df_a, df_b, desv_n, vol_n, z_entrada, rev_frac, hold_max)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zd = ind["zd"].to_numpy()
    d = ind["d"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    valid = ~np.isnan(zd) & ~np.isnan(d) & vol_ok

    en_l = np.zeros(n, dtype=bool)
    ex_l = np.zeros(n, dtype=bool)
    en_c = np.zeros(n, dtype=bool)
    ex_c = np.zeros(n, dtype=bool)

    # estado de posición: 0 = plano, 1 = largo spread, -1 = corto spread
    posicion = 0
    d_entrada = 0.0
    d_acum = 0.0
    barras_en_pos = 0

    for i in range(n):
        if not np.isfinite(zd[i]) or not np.isfinite(d[i]):
            # sin dato valido, si hay posicion abierta seguimos contando pero no podemos evaluar reversion con este dato
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        ex_l[i] = True
                    else:
                        ex_c[i] = True
                    posicion = 0
                    d_acum = 0.0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if valid[i]:
                if zd[i] < -z_entrada:
                    en_l[i] = True
                    posicion = 1
                    d_acum = d[i]
                    d_entrada = abs(d[i])
                    barras_en_pos = 1
                elif zd[i] > z_entrada:
                    en_c[i] = True
                    posicion = -1
                    d_acum = d[i]
                    d_entrada = abs(d[i])
                    barras_en_pos = 1
        else:
            d_acum += d[i]
            barras_en_pos += 1

            reverted = False
            if d_entrada > 0:
                if posicion == 1:
                    # entramos porque d era muy negativo; reversion = d_acum sube hacia 0/positivo
                    recuperado = d_acum - (-d_entrada)
                    if recuperado >= rev_frac * d_entrada:
                        reverted = True
                else:
                    recuperado = (-d_acum) - (-d_entrada)
                    if recuperado >= rev_frac * d_entrada:
                        reverted = True

            if reverted or barras_en_pos >= hold_max:
                if posicion == 1:
                    ex_l[i] = True
                else:
                    ex_c[i] = True
                posicion = 0
                d_acum = 0.0
                barras_en_pos = 0

    entradas_largo = pd.Series(en_l, index=idx)
    salidas_largo = pd.Series(ex_l, index=idx)
    entradas_corto = pd.Series(en_c, index=idx)
    salidas_corto = pd.Series(ex_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto