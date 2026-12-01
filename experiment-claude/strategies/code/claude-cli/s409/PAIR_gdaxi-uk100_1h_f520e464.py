import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_win": (60, 500, "int"),
    "norm_win": (20, 180, "int"),
    "umbral": (0.5, 2.5, "float"),
    "vol_cap": (1.0, 2.5, "float"),
    "hold_max": (2, 12, "int"),
}


def _core(df_a, df_b, beta_win, norm_win, umbral, vol_cap, hold_max):
    """Calculo compartido entre indicators() y generate_signals().
    Ancla la senal al salto de reapertura europea entre gdaxi (A) y uk100 (B).
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Beta movil por regresion simple (cov/var) sobre las ultimas beta_win barras, causal.
    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = cov_ab / var_b

    s = log_a - beta * log_b  # log-spread

    # Agrupacion por dia calendario: cada nuevo dia = nueva sesion europea tras el hueco
    # fuera de sesion (cierre americano + tramo asiatico).
    day_key = pd.Series(idx.date, index=idx)

    bar_num = s.groupby(day_key).cumcount()  # 0 = primera barra cerrada de la sesion (reapertura)

    daily_first = s.groupby(day_key).first()
    daily_last = s.groupby(day_key).last()
    day_length = s.groupby(day_key).size()

    # Nivel de cierre de la sesion europea ANTERIOR, disponible desde la primera
    # barra del dia actual (solo usa dias ya terminados -> sin fuga de informacion).
    prev_eod_by_date = daily_last.shift(1)
    prev_eod = day_key.map(prev_eod_by_date)

    # Longitud esperada de la sesion, estimada con la longitud de la sesion anterior
    # (ya cerrada), usada solo como aproximacion causal de "fin de sesion".
    expected_len_by_date = day_length.shift(1)
    expected_len = day_key.map(expected_len_by_date)

    # Salto de reapertura (d) por dia: diferencia entre el spread en la primera barra
    # cerrada del dia y el spread al cierre de la sesion anterior.
    d_by_date = daily_first - prev_eod_by_date

    # Normalizacion por la dispersion de los ultimos norm_win saltos de reapertura,
    # usando solo saltos de dias PREVIOS (shift(1) excluye el salto del propio dia).
    std_prev_by_date = d_by_date.rolling(norm_win).std().shift(1)
    d_norm_by_date = d_by_date / std_prev_by_date

    d_norm = day_key.map(d_norm_by_date)

    # Filtro de regimen: rango verdadero medio (proxy |delta spread|) 10 vs 100 barras.
    spread_chg = s.diff().abs()
    atr10 = spread_chg.rolling(10).mean()
    atr100 = spread_chg.rolling(100).mean()
    vol_ratio = atr10 / atr100

    out = {
        "idx": idx,
        "s": s,
        "beta": beta,
        "bar_num": bar_num,
        "prev_eod": prev_eod,
        "expected_len": expected_len,
        "d_norm": d_norm,
        "vol_ratio": vol_ratio,
    }
    return out


def indicators(df_a, df_b, beta_win, norm_win, umbral, vol_cap, hold_max):
    c = _core(df_a, df_b, beta_win, norm_win, umbral, vol_cap, hold_max)
    out = pd.DataFrame(index=c["idx"])
    out["beta"] = c["beta"]
    out["spread"] = c["s"]
    out["prev_eod_spread"] = c["prev_eod"]
    out["d_normalizado"] = c["d_norm"]
    out["bar_en_sesion"] = c["bar_num"]
    out["sesion_esperada_barras"] = c["expected_len"]
    out["vol_ratio_10_100"] = c["vol_ratio"]
    return out


def generate_signals(df_a, df_b, beta_win, norm_win, umbral, vol_cap, hold_max):
    c = _core(df_a, df_b, beta_win, norm_win, umbral, vol_cap, hold_max)

    s = c["s"]
    bar_num = c["bar_num"]
    prev_eod = c["prev_eod"]
    expected_len = c["expected_len"]
    d_norm = c["d_norm"]
    vol_ratio = c["vol_ratio"]

    is_first_bar = bar_num == 0
    regime_ok = vol_ratio <= vol_cap

    # Entrada: la dislocacion nace en la propia reapertura (primera barra cerrada del dia).
    long_entry_raw = is_first_bar & (d_norm < -umbral) & regime_ok
    short_entry_raw = is_first_bar & (d_norm > umbral) & regime_ok

    entradas_largo = long_entry_raw.fillna(False)
    entradas_corto = short_entry_raw.fillna(False) & (~entradas_largo)

    # Salidas: (a) el spread recupera el nivel de cierre de la sesion anterior,
    # (b) aproximacion causal de fin de sesion europea del mismo dia,
    # (c) limite de barras en posicion (la entrada siempre ocurre en bar_num==0,
    #     por lo que bar_num coincide con las barras transcurridas desde la entrada).
    fin_sesion_flag = bar_num >= (expected_len - 1)
    hold_exceed = bar_num >= hold_max

    cond_recover_long = s >= prev_eod
    cond_recover_short = s <= prev_eod

    salidas_largo_raw = cond_recover_long | fin_sesion_flag | hold_exceed
    salidas_corto_raw = cond_recover_short | fin_sesion_flag | hold_exceed

    salidas_largo = salidas_largo_raw.fillna(False) & (~entradas_largo)
    salidas_corto = salidas_corto_raw.fillna(False) & (~entradas_corto)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto