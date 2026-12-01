import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversion del spread eurusd-gbpusd en 4h
# Tipo: pairs_mean_reversion
#
# s = log(close_eurusd) - log(close_gbpusd)
# z = (s - media_movil(s, ventana)) / desviacion_movil(s, ventana)
#
# Largo el spread (comprar A=eurusd, vender B=gbpusd) cuando z < -umbral_entrada
# Corto el spread (vender A=eurusd, comprar B=gbpusd) cuando z > +umbral_entrada
# Filtro de volatilidad: solo se opera si la desviacion movil de s en la
# ventana actual supera su propia mediana movil de los ultimos ventana_vol
# valores (evita operar cuando el residuo esta comprimido).
# Salida por reversion (|z| < umbral_salida) o por tiempo (hold_max barras).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "ventana_vol": (60, 250, "int"),
}


def _preparar_spread(df_a, df_b, ventana, ventana_vol):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)
    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    std_s = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media_s) / std_s

    std_mediana = std_s.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    filtro_vol = std_s > std_mediana
    filtro_vol = filtro_vol.fillna(False)

    return idx, s, media_s, std_s, z, std_mediana, filtro_vol


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, ventana_vol):
    idx, s, media_s, std_s, z, std_mediana, filtro_vol = _preparar_spread(
        df_a, df_b, ventana, ventana_vol
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_spread"] = media_s
    out["std_spread"] = std_s
    out["z"] = z
    out["std_mediana_vol"] = std_mediana
    out["filtro_vol_activo"] = filtro_vol
    out["umbral_entrada_sup"] = umbral_entrada
    out["umbral_entrada_inf"] = -umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max_barras"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, ventana_vol):
    idx, s, media_s, std_s, z, std_mediana, filtro_vol = _preparar_spread(
        df_a, df_b, ventana, ventana_vol
    )

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        z_i = z_vals[i]
        z_valido = not np.isnan(z_i)

        if position == 0:
            if z_valido and filtro_vals[i]:
                if z_i < -umbral_entrada:
                    position = 1
                    bars_in_trade = 0
                    entradas_largo[i] = True
                elif z_i > umbral_entrada:
                    position = -1
                    bars_in_trade = 0
                    entradas_corto[i] = True
        else:
            bars_in_trade += 1
            salir = False
            if z_valido and abs(z_i) < umbral_salida:
                salir = True
            elif bars_in_trade >= hold_max:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto