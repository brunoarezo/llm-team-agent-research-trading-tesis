import pandas as pd
import numpy as np

# Asunción de orden de instrumentos (según el contrato "Instrumentos: xauusd, xagusd"):
#   df_a -> xauusd (oro)
#   df_b -> xagusd (plata)
#
# "Largo spread" (contrato) = comprar A (oro) y vender B (plata)
#   -> corresponde a "spread caro" de la idea (plata sobrerreaccionó al alza vs oro)
# "Corto spread" (contrato) = vender A (oro) y comprar B (plata)
#   -> corresponde a "spread barato" de la idea (plata sobrerreaccionó a la baja vs oro)

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "umbral_k": (0.5, 4.0, "float"),
    "percentil_filtro": (0.5, 0.99, "float"),
    "frac_reversion": (0.1, 0.9, "float"),
    "hold_max": (5, 150, "int"),
}


def _calcular_diff_normalizada(df_a, df_b, ventana):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    std_a = ret_a.rolling(ventana).std()
    std_b = ret_b.rolling(ventana).std()

    norm_a = ret_a / std_a
    norm_b = ret_b / std_b

    diff = norm_b - norm_a  # exceso de plata sobre oro, en unidades de retorno normalizado
    return ret_a, ret_b, std_a, std_b, norm_a, norm_b, diff


def indicators(df_a, df_b, ventana, umbral_k, percentil_filtro, frac_reversion, hold_max):
    ret_a, ret_b, std_a, std_b, norm_a, norm_b, diff = _calcular_diff_normalizada(
        df_a, df_b, ventana
    )

    # Ventana ampliada, fija en función de "ventana", para estimar el percentil
    # reciente de la volatilidad de la plata (evita entrar en cambios de régimen).
    L = ventana * 4
    vol_threshold = std_b.rolling(L, min_periods=ventana).quantile(percentil_filtro)
    vol_ok = std_b <= vol_threshold

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["diff"] = diff
    out["umbral_largo"] = umbral_k
    out["umbral_corto"] = -umbral_k
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df_a, df_b, ventana, umbral_k, percentil_filtro, frac_reversion, hold_max):
    _, _, std_a, std_b, norm_a, norm_b, diff = _calcular_diff_normalizada(df_a, df_b, ventana)

    L = ventana * 4
    vol_threshold = std_b.rolling(L, min_periods=ventana).quantile(percentil_filtro)
    vol_ok = std_b <= vol_threshold

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    diff_vals = diff.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    in_pos = False
    direction = 0  # +1 = largo spread, -1 = corto spread
    entry_excess = 0.0
    cum_diff = 0.0
    bars_held = 0

    for i in range(n):
        d = diff_vals[i]
        ok = vol_ok_vals[i]

        if np.isnan(d) or (isinstance(ok, float) and np.isnan(ok)):
            continue

        if not in_pos:
            if bool(ok):
                if d > umbral_k:
                    entradas_largo.iat[i] = True
                    in_pos = True
                    direction = 1
                    entry_excess = d
                    cum_diff = d
                    bars_held = 0
                elif d < -umbral_k:
                    entradas_corto.iat[i] = True
                    in_pos = True
                    direction = -1
                    entry_excess = d
                    cum_diff = d
                    bars_held = 0
        else:
            bars_held += 1
            cum_diff += d

            if direction == 1:
                reverted = cum_diff <= entry_excess * (1.0 - frac_reversion)
                sign_change = cum_diff <= 0.0
                if reverted or sign_change or bars_held >= hold_max:
                    salidas_largo.iat[i] = True
                    in_pos = False
                    direction = 0
            else:
                reverted = cum_diff >= entry_excess * (1.0 - frac_reversion)
                sign_change = cum_diff >= 0.0
                if reverted or sign_change or bars_held >= hold_max:
                    salidas_corto.iat[i] = True
                    in_pos = False
                    direction = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto