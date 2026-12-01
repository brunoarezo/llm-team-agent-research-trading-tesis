import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_win": (20, 150, "int"),
    "vol_win": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "shock_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}

# Sesión de contado americana en minutos desde medianoche UTC: 14:30 - 21:00
_SESSION_START_MIN = 14 * 60 + 30
_SESSION_END_MIN = 21 * 60
_LAST_BAR_MIN = _SESSION_END_MIN - 15  # 20:45, última barra de 15min que cierra a las 21:00


def indicators(df_a, df_b, beta_win, vol_win, umbral_z, shock_mult, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r_a = np.log(a["close"]).diff()
    r_b = np.log(b["close"]).diff()

    # Beta rodante corta, desplazada una barra: solo información pasada.
    cov_ab = r_a.rolling(beta_win).cov(r_b)
    var_b = r_b.rolling(beta_win).var()
    beta = (cov_ab / var_b).shift(1)

    resid = r_a - beta * r_b

    resid_std = resid.rolling(vol_win).std().shift(1)
    z = resid / resid_std

    r_b_std = r_b.rolling(vol_win).std().shift(1)
    # Filtro de choque idiosincrático: el mercado agregado (sp500) no está en
    # un movimiento macro amplio, así el residuo grande solo puede venir del
    # desequilibrio de ejecución de una sola pata.
    shock_ok = r_b.abs() <= (shock_mult * r_b_std)

    minutes = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    is_session = (minutes >= _SESSION_START_MIN) & (minutes < _SESSION_END_MIN)
    prev_in_session = is_session.shift(1, fill_value=False)
    first_bar = is_session & (~prev_in_session)
    last_bar = minutes == _LAST_BAR_MIN

    eligible = is_session & (~first_bar)

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["beta"] = beta
    out["resid"] = resid
    out["resid_std"] = resid_std
    out["z"] = z
    out["r_b_std"] = r_b_std
    out["shock_ok"] = shock_ok
    out["is_session"] = is_session
    out["first_bar"] = first_bar
    out["last_bar"] = last_bar
    out["eligible"] = eligible
    return out


def generate_signals(df_a, df_b, beta_win, vol_win, umbral_z, shock_mult, hold_bars):
    ind = indicators(df_a, df_b, beta_win, vol_win, umbral_z, shock_mult, hold_bars)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    shock_ok = ind["shock_ok"].to_numpy()
    eligible = ind["eligible"].to_numpy()
    is_session = ind["is_session"].to_numpy()
    last_bar = ind["last_bar"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (largo ndx / corto sp500), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            zi = z[i]
            if eligible[i] and shock_ok[i] and not np.isnan(zi):
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            # Cierre forzoso al final de la sesión americana (no overnight),
            # o por límite de barras mantenidas.
            force_close = bool(last_bar[i]) or (not bool(is_session[i]))
            time_close = bars_in_pos >= hold_bars
            if position == 1 and (time_close or force_close):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (time_close or force_close):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto