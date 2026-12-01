import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "k_asym": (1.2, 5.0, "float"),
    "n_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, k_asym, n_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desvio.replace(0, np.nan)

    vol_med_a = vol_a.rolling(ventana, min_periods=ventana).median()
    vol_med_b = vol_b.rolling(ventana, min_periods=ventana).median()
    actividad_a = vol_a / vol_med_a.replace(0, np.nan)
    actividad_b = vol_b / vol_med_b.replace(0, np.nan)

    mov_a = log_a.diff().abs()
    mov_b = log_b.diff().abs()
    a_se_movio_mas = mov_a >= mov_b

    ratio_asimetria = pd.Series(
        np.where(
            a_se_movio_mas,
            actividad_a / actividad_b.replace(0, np.nan),
            actividad_b / actividad_a.replace(0, np.nan),
        ),
        index=spread.index,
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "z": z,
            "actividad_a": actividad_a,
            "actividad_b": actividad_b,
            "ratio_asimetria": ratio_asimetria,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, k_asym, n_hold):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, k_asym, n_hold)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    ratio_vals = ind["ratio_asimetria"].to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = ratio_vals[i]

        if np.isnan(zi):
            continue

        asim_ok = (not np.isnan(ri)) and (ri >= k_asym)

        if posicion != 0:
            barras_en_pos += 1
            salir_por_reversión = abs(zi) < z_salida
            salir_por_tiempo = barras_en_pos >= n_hold
            if salir_por_reversión or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if zi < -z_entrada and asim_ok:
            entradas_largo.iloc[i] = True
            posicion = 1
            barras_en_pos = 0
        elif zi > z_entrada and asim_ok:
            entradas_corto.iloc[i] = True
            posicion = -1
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto