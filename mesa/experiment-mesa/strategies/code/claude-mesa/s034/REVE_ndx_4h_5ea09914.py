import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_noche": (0.5, 2.0, "float"),
    "n_escala": (5, 15, "int"),
    "frac_objetivo": (0.2, 1.0, "float"),
}


def _dia_series(df, hour_target):
    """Serie indexada por fecha natural (normalizada) con el close, la
    validez (high>low & volume>0) y el timestamp real de la barra que cae
    en la hora `hour_target` del broker."""
    hours = df.index.hour
    mask = hours == hour_target
    day = df.index.normalize()[mask]
    ts = df.index[mask]
    close = df["close"].values[mask]
    valid = ((df["high"] > df["low"]) & (df["volume"] > 0)).values[mask]

    s_close = pd.Series(close, index=day)
    s_valid = pd.Series(valid, index=day)
    s_ts = pd.Series(ts, index=day)

    s_close = s_close[~s_close.index.duplicated(keep="last")]
    s_valid = s_valid[~s_valid.index.duplicated(keep="last")]
    s_ts = s_ts[~s_ts.index.duplicated(keep="last")]
    return s_close.sort_index(), s_valid.sort_index(), s_ts.sort_index()


def _calc(df, umbral_noche, n_escala, frac_objetivo):
    close12, valid12, ts12 = _dia_series(df, 12)
    close16, valid16, ts16 = _dia_series(df, 16)
    close20, valid20, ts20 = _dia_series(df, 20)

    dias = close12.index
    one_day = pd.Timedelta(days=1)

    r_noche = pd.Series(np.nan, index=dias)
    r_contado_prev = pd.Series(np.nan, index=dias)

    for d in dias:
        d_prev = d - one_day
        if d_prev not in close20.index or d_prev not in close12.index:
            continue
        if not (bool(valid12.get(d, False)) and bool(valid20.get(d_prev, False))
                and bool(valid12.get(d_prev, False))):
            continue
        A = close20.loc[d_prev]
        B = close12.loc[d]
        C_prev12 = close12.loc[d_prev]
        if A <= 0 or B <= 0 or C_prev12 <= 0:
            continue
        rc_prev = math.log(A / C_prev12)
        if rc_prev < 0:
            continue
        r_contado_prev.loc[d] = rc_prev
        r_noche.loc[d] = math.log(B / A)

    # mediana causal sobre las n_escala noches naturales VALIDAS anteriores,
    # excluyendo la noche actual (shift(1))
    valid_mask = r_noche.notna()
    abs_valid = r_noche[valid_mask].abs()
    med_valid = abs_valid.rolling(window=n_escala, min_periods=n_escala).median().shift(1)
    med = pd.Series(np.nan, index=dias)
    med.loc[med_valid.index] = med_valid.values

    objetivo = close12.reindex(dias) * np.exp(frac_objetivo * r_noche.abs())

    return {
        "dias": dias,
        "close12": close12, "valid12": valid12, "ts12": ts12,
        "close16": close16, "valid16": valid16, "ts16": ts16,
        "close20": close20, "valid20": valid20, "ts20": ts20,
        "r_noche": r_noche,
        "r_contado_prev": r_contado_prev,
        "med": med,
        "objetivo": objetivo,
    }


def indicators(df, umbral_noche, n_escala, frac_objetivo):
    calc = _calc(df, umbral_noche, n_escala, frac_objetivo)

    out = pd.DataFrame(
        np.nan,
        index=df.index,
        columns=["r_noche", "r_contado_prev", "med_noche", "objetivo"],
    )

    ts12 = calc["ts12"]
    dias = calc["dias"]

    tabla = pd.DataFrame({
        "r_noche": calc["r_noche"],
        "r_contado_prev": calc["r_contado_prev"],
        "med_noche": calc["med"],
        "objetivo": calc["objetivo"],
    }, index=dias)
    tabla["ts"] = ts12.reindex(dias)
    tabla = tabla.dropna(subset=["ts"])

    if len(tabla) > 0:
        out.loc[tabla["ts"].values, ["r_noche", "r_contado_prev", "med_noche", "objetivo"]] = \
            tabla[["r_noche", "r_contado_prev", "med_noche", "objetivo"]].values

    return out


def generate_signals(df, umbral_noche, n_escala, frac_objetivo):
    calc = _calc(df, umbral_noche, n_escala, frac_objetivo)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    r_noche = calc["r_noche"]
    med = calc["med"]
    objetivo = calc["objetivo"]
    ts12 = calc["ts12"]
    ts16, close16, valid16 = calc["ts16"], calc["close16"], calc["valid16"]
    ts20, close20 = calc["ts20"], calc["close20"]

    for d in calc["dias"]:
        rn = r_noche.get(d, np.nan)
        m = med.get(d, np.nan)
        if pd.isna(rn) or pd.isna(m):
            continue
        if not (rn <= -umbral_noche * m):
            continue

        ts_entry = ts12.get(d)
        if ts_entry is None:
            continue

        entries.loc[ts_entry] = True
        target = objetivo.loc[d]

        exit_ts = None
        ts_16 = ts16.get(d)
        if ts_16 is not None and bool(valid16.get(d, False)) and close16.loc[d] >= target:
            exit_ts = ts_16
        else:
            ts_20 = ts20.get(d)
            if ts_20 is not None:
                exit_ts = ts_20
            elif ts_16 is not None:
                exit_ts = ts_16

        if exit_ts is not None:
            exits.loc[exit_ts] = True

    return entries, exits