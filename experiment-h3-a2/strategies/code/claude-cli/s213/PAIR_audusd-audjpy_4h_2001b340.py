import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-cociente de las dos patas (audusd / audjpy): serie con anclaje al usdjpy sintético.
    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    sigma = log_ratio.rolling(window=z_window, min_periods=z_window).std()
    z = (log_ratio - media) / sigma

    # Régimen de volatilidad: desviación típica reciente vs su mediana histórica (ventana 4x mayor, trailing).
    vol_window = z_window * 4
    sigma_mediana = sigma.rolling(window=vol_window, min_periods=vol_window).median()
    vol_ratio = sigma / sigma_mediana
    vol_ok = vol_ratio <= vol_cap

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana"] = sigma_mediana
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    out["umbral_entrada"] = float(z_entry)
    out["umbral_salida"] = float(z_exit)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    # Condiciones "crudas" (sin estado), evaluadas barra a barra sobre datos ya cerrados.
    entrada_largo_raw = ((z < -z_entry) & vol_ok).fillna(False).to_numpy()
    entrada_corto_raw = ((z > z_entry) & vol_ok).fillna(False).to_numpy()
    salida_largo_z = (z >= -z_exit).fillna(False).to_numpy()
    salida_corto_z = (z <= z_exit).fillna(False).to_numpy()

    idx = df_a.index
    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        exited_from = 0  # dirección que se acaba de cerrar en esta misma barra (0 = ninguna)

        if position == 1:
            bars_in_pos += 1
            # Salida por reversión, por giro directo hacia el lado contrario, o por tiempo máximo.
            if salida_largo_z[i] or entrada_corto_raw[i] or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                exited_from = 1
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if salida_corto_z[i] or entrada_largo_raw[i] or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                exited_from = -1
                position = 0
                bars_in_pos = 0

        if position == 0:
            if exited_from == -1 and entrada_largo_raw[i]:
                # Giro directo corto -> largo: la salida ya se emitió arriba en esta misma barra.
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 1
            elif exited_from == 1 and entrada_corto_raw[i]:
                # Giro directo largo -> corto: la salida ya se emitió arriba en esta misma barra.
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 1
            elif exited_from == 0:
                # Barra normal, ya estaba plano antes de esta barra.
                if entrada_largo_raw[i] and not entrada_corto_raw[i]:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 1
                elif entrada_corto_raw[i] and not entrada_largo_raw[i]:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 1

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )