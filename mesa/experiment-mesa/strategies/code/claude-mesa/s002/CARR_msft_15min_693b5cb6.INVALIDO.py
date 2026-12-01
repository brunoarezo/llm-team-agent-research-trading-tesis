import numpy as np
import pandas as pd
import math

# =====================================================================
# Carry de la provision de liquidez al flujo obligado del tramo de
# cierre en Microsoft: compra del descuento sobre el VWAP con
# actividad ya elevada.
#
# Todo el calculo es causal: VWAP es la acumulada intradia hasta la
# barra evaluada inclusive; sigma_barra y med_vol se calculan unicamente
# con las ultimas vent_ref SESIONES COMPLETAS (26 barras de 15min)
# ANTERIORES a la sesion en curso -> nunca usan la sesion actual.
# =====================================================================

PARAM_SPACE = {
    "k_desv_vwap": (0.5, 3.0, "float"),
    "vol_rel_min": (1.0, 2.0, "float"),
    "barras_antes_cierre": (6, 20, "int"),
    "vent_ref": (20, 120, "int"),
}


def _session_structures(df):
    """Estructuras base reutilizadas por indicators() y generate_signals()."""
    idx = df.index
    session_date = pd.Series(idx.normalize() if hasattr(idx, "normalize") else idx.date,
                              index=idx)
    # Si normalize() devuelve timestamps, reducimos a fecha pura para agrupar por sesion.
    if np.issubdtype(session_date.dtype, np.datetime64):
        session_date = session_date.dt.date

    n_bars = session_date.map(session_date.value_counts())
    valid = (n_bars == 26)

    pos = session_date.groupby(session_date).cumcount()
    # pos anterior se calculo mal si se usa groupby sobre la serie misma; recalculamos correcto:
    pos = df.groupby(session_date).cumcount()
    neg_pos = pos - n_bars  # -26 .. -1 para sesiones validas

    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    cum_pv = pv.groupby(session_date).cumsum()
    cum_vol = volume.groupby(session_date).cumsum()
    vwap = cum_pv / cum_vol

    # Retorno log de barra, nulo en la primera barra de cada sesion (evita salto overnight)
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.where(pos != 0, np.nan)

    return session_date, n_bars, valid, pos, neg_pos, vwap, log_ret


def _reference_stats(df, session_date, valid, pos, neg_pos, log_ret, vent_ref):
    """sigma_barra (pooled) y mediana de volumen por posicion negativa,
    usando SOLO las ultimas vent_ref sesiones COMPLETAS anteriores."""
    volume = df["volume"]

    session_valid_flag = valid.groupby(session_date).first()
    complete_dates = session_valid_flag[session_valid_flag].index

    ret_valid = log_ret.where(valid, np.nan)
    sumsq = ret_valid.pow(2).groupby(session_date).sum()
    sumr = ret_valid.groupby(session_date).sum()
    cnt = ret_valid.groupby(session_date).count()

    sumsq = sumsq.loc[sumsq.index.isin(complete_dates)].sort_index()
    sumr = sumr.loc[sumr.index.isin(complete_dates)].sort_index()
    cnt = cnt.loc[cnt.index.isin(complete_dates)].sort_index()

    roll_sumsq = sumsq.rolling(vent_ref, min_periods=vent_ref).sum().shift(1)
    roll_sumr = sumr.rolling(vent_ref, min_periods=vent_ref).sum().shift(1)
    roll_cnt = cnt.rolling(vent_ref, min_periods=vent_ref).sum().shift(1)

    mean_r = roll_sumr / roll_cnt
    var_r = (roll_sumsq / roll_cnt) - mean_r**2
    var_r = var_r.clip(lower=0.0)
    sigma_session = np.sqrt(var_r)

    sigma_dict = sigma_session.to_dict()
    sigma_barra = session_date.map(sigma_dict).astype(float)

    # Mediana de volumen por posicion negativa, mismas sesiones completas previas
    tmp = pd.DataFrame({
        "date": session_date[valid].values,
        "pos": neg_pos[valid].values,
        "vol": volume[valid].values,
    })
    pivot_vol = tmp.pivot_table(index="date", columns="pos", values="vol", aggfunc="first")
    pivot_vol = pivot_vol.sort_index()
    med_roll = pivot_vol.rolling(vent_ref, min_periods=vent_ref).median().shift(1)

    med_dict = med_roll.stack().to_dict()  # claves (date, pos)
    keys = list(zip(session_date.values, neg_pos.values))
    med_vol = pd.Series([med_dict.get(k, np.nan) for k in keys], index=df.index)

    return sigma_barra, med_vol


def indicators(df, k_desv_vwap, vol_rel_min, barras_antes_cierre, vent_ref):
    session_date, n_bars, valid, pos, neg_pos, vwap, log_ret = _session_structures(df)
    sigma_barra, med_vol = _reference_stats(
        df, session_date, valid, pos, neg_pos, log_ret, vent_ref
    )

    close = df["close"]
    volume = df["volume"]

    discount = (close - vwap) / close
    vol_ratio = volume / med_vol

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["discount_bps"] = discount * 10000.0
    out["sigma_barra_bps"] = sigma_barra * 10000.0
    out["vol_ratio"] = vol_ratio
    out["neg_pos"] = neg_pos.astype(float)
    out["valid_session"] = valid.astype(float)
    out["in_window"] = ((neg_pos >= -barras_antes_cierre) & (neg_pos <= -6)).astype(float)
    return out


def generate_signals(df, k_desv_vwap, vol_rel_min, barras_antes_cierre, vent_ref):
    session_date, n_bars, valid, pos, neg_pos, vwap, log_ret = _session_structures(df)
    sigma_barra, med_vol = _reference_stats(
        df, session_date, valid, pos, neg_pos, log_ret, vent_ref
    )

    close = df["close"]
    volume = df["volume"]

    discount = (close - vwap) / close
    in_window = (neg_pos >= -barras_antes_cierre) & (neg_pos <= -6)

    cond_descuento = discount <= (-k_desv_vwap * sigma_barra)
    cond_volumen = volume >= (vol_rel_min * med_vol)

    candidate = (
        valid
        & in_window
        & cond_descuento.fillna(False)
        & cond_volumen.fillna(False)
    )

    # Maximo una entrada por sesion: la primera barra candidata en orden cronologico
    running_count = candidate.groupby(session_date).cumsum()
    entries = candidate & (running_count == 1)

    # Salida incondicional en la barra de posicion -2 de cada sesion valida
    exits = valid & (neg_pos == -2)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits