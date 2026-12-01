import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_momentum": (2, 12, "int"),
    "shock_k": (0.6, 2.5, "float"),
    "entry_k": (0.6, 2.5, "float"),
    "exit_k": (0.1, 1.0, "float"),
    "max_bars": (4, 24, "int"),
}


def _log_return_k(close, k):
    return np.log(close / close.shift(k))


def indicators(df_a, df_b, k_momentum, shock_k, entry_k, exit_k, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = _log_return_k(close_a, k_momentum)
    r_b = _log_return_k(close_b, k_momentum)

    ret1_a = np.log(close_a / close_a.shift(1))
    ret1_b = np.log(close_b / close_b.shift(1))

    sd_a = ret1_a.rolling(500, min_periods=50).std()
    sd_b = ret1_b.rolling(500, min_periods=50).std()

    sd_a_safe = sd_a.replace(0.0, np.nan)
    sd_b_safe = sd_b.replace(0.0, np.nan)

    zr_a = r_a / (sd_a_safe * np.sqrt(k_momentum))
    zr_b = r_b / (sd_b_safe * np.sqrt(k_momentum))

    desfase = zr_a - zr_b

    idx = df_a.index
    if isinstance(idx, pd.DatetimeIndex):
        hour = idx.hour
    else:
        hour = pd.to_datetime(idx).hour
    fuera_ventana_asia = ~((hour >= 0) & (hour < 6))
    fuera_ventana_asia = pd.Series(fuera_ventana_asia, index=idx)

    shock_activo = zr_b.abs() > shock_k

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["sd_a"] = sd_a
    out["sd_b"] = sd_b
    out["zr_a"] = zr_a
    out["zr_b"] = zr_b
    out["desfase"] = desfase
    out["shock_activo"] = shock_activo
    out["fuera_ventana_asia"] = fuera_ventana_asia

    return out


def generate_signals(df_a, df_b, k_momentum, shock_k, entry_k, exit_k, max_bars):
    ind = indicators(df_a, df_b, k_momentum, shock_k, entry_k, exit_k, max_bars)
    desfase = ind["desfase"]
    shock_activo = ind["shock_activo"]
    fuera_ventana = ind["fuera_ventana_asia"]

    valid = desfase.notna() & shock_activo.notna() & fuera_ventana.notna()

    condicion_barato = (desfase < -entry_k) & shock_activo & fuera_ventana & valid
    condicion_caro = (desfase > entry_k) & shock_activo & fuera_ventana & valid

    n = len(desfase)
    entradas_largo = pd.Series(False, index=desfase.index)
    salidas_largo = pd.Series(False, index=desfase.index)
    entradas_corto = pd.Series(False, index=desfase.index)
    salidas_corto = pd.Series(False, index=desfase.index)

    stop_ancho = entry_k + 1.0  # STOP_WIDEN fijo, no libre (derivado de entry_k)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    desfase_vals = desfase.values
    barato_vals = condicion_barato.values
    caro_vals = condicion_caro.values
    valid_vals = valid.values

    for i in range(n):
        d = desfase_vals[i]
        es_valido = valid_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if es_valido:
                if abs(d) < exit_k:
                    salir = True
                elif d < -stop_ancho:
                    salir = True
            if not es_valido or barras_en_pos >= max_bars:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if es_valido:
                if abs(d) < exit_k:
                    salir = True
                elif d > stop_ancho:
                    salir = True
            if not es_valido or barras_en_pos >= max_bars:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto