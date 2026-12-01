import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_win": (10, 60, "int"),
    "imp_win": (2, 12, "int"),
    "imp_k": (0.5, 3.0, "float"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df_a, df_b, ma_win, imp_win, imp_k, z_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a.diff()
    r_b = log_b.diff()

    dolar_comun = (r_a + r_b) / 2.0
    divergencia = r_a - r_b

    s = log_a - log_b
    s_diff = s.diff()

    ma_corta = s.rolling(ma_win).mean()
    sd_cambios = s_diff.rolling(ma_win).std()

    d = s - ma_corta
    z_corto = d / sd_cambios.replace(0.0, np.nan)

    sd_dolar = dolar_comun.rolling(ma_win).std()
    impulso_dolar_acum = dolar_comun.rolling(imp_win).sum()
    umbral_impulso = imp_k * sd_dolar
    impulso_activo = impulso_dolar_acum.abs() > umbral_impulso

    hora = pd.Series(s.index.hour, index=s.index)
    ventana_liquida = (hora >= 13) & (hora < 17)

    out = pd.DataFrame(index=s.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["dolar_comun"] = dolar_comun
    out["divergencia"] = divergencia
    out["spread"] = s
    out["ma_corta"] = ma_corta
    out["sd_cambios"] = sd_cambios
    out["z_corto"] = z_corto
    out["sd_dolar"] = sd_dolar
    out["impulso_dolar_acum"] = impulso_dolar_acum
    out["umbral_impulso"] = umbral_impulso
    out["impulso_activo"] = impulso_activo
    out["ventana_liquida"] = ventana_liquida
    out["hora"] = hora

    return out


def generate_signals(df_a, df_b, ma_win, imp_win, imp_k, z_entry, hold_max):
    ind = indicators(df_a, df_b, ma_win, imp_win, imp_k, z_entry, hold_max)

    z = ind["z_corto"]
    impulso_activo = ind["impulso_activo"].fillna(False)
    ventana_liquida = ind["ventana_liquida"].fillna(False)
    hora = ind["hora"]

    z_exit = z_entry * 0.4

    valid = z.notna()

    condicion_entrada = impulso_activo & ventana_liquida & valid

    entradas_largo = condicion_entrada & (z < -z_entry)
    entradas_corto = condicion_entrada & (z > z_entry)

    # exclusividad estricta
    entradas_largo = entradas_largo & ~entradas_corto

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # fin de la ventana líquida del día: última barra con ventana_liquida=True
    # antes de que pase a False (o cambie de día). Se calcula de forma causal
    # detectando la transición True -> False en la siguiente barra, pero como
    # salida se marca en la barra actual (cierre de la última barra líquida),
    # lo cual es información ya disponible en t (no futura): usamos el propio
    # flag de la barra actual junto con el de la próxima solo para decidir en
    # tiempo real vía estado de posición, no accediendo a datos futuros aquí.
    # Por ello la lógica de "última barra de la ventana" se resuelve en el bucle
    # de posición más abajo usando solo información hasta t.

    z_vals = z.values
    ventana_vals = ventana_liquida.values
    valid_vals = valid.values

    posicion = 0  # 1 largo spread, -1 corto spread, 0 plano
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.values.copy()
    entradas_corto_arr = entradas_corto.values.copy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion != 0:
            barras_en_pos += 1
            z_now = z_vals[i]
            salir_z = valid_vals[i] and (abs(z_now) < z_exit) if not np.isnan(z_now) else False
            salir_hold = barras_en_pos >= hold_max
            salir_ventana = not ventana_vals[i]

            if salir_z or salir_hold or salir_ventana:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                # no reabrir en la misma barra de salida
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0
        else:
            # ya hay posición abierta este tramo, no permitir nueva entrada
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto