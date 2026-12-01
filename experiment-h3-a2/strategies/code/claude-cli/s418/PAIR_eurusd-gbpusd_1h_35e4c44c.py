import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent": (24, 240, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hora_inicio": (0, 23, "int"),
    "hold_max": (2, 24, "int"),
}

# Hora fija (hora del servidor) en la que se considera que termina la sesión
# europea de la mañana y el arbitrajista triangular ya está presente.
_FIN_SESION_EUROPEA = 11


def indicators(df_a, df_b, vent, umbral_z, umbral_salida, hora_inicio, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    # La ventana de media/desvtip termina en la barra ANTERIOR (shift(1)),
    # tal como pide la idea: nunca se usa el propio valor actual del spread
    # para calcular sus propios estadísticos.
    media = spread.rolling(vent, min_periods=vent).mean().shift(1)
    desvtip = spread.rolling(vent, min_periods=vent).std(ddof=0).shift(1)
    desvtip_safe = desvtip.replace(0.0, np.nan)
    z = (spread - media) / desvtip_safe

    vent_corta = max(int(vent / 4), 2)
    desvtip_corta = spread.rolling(vent_corta, min_periods=vent_corta).std(ddof=0).shift(1)

    vol_ratio = desvtip_corta / desvtip_safe

    hora = pd.Series(spread.index.hour, index=spread.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvtip": desvtip,
            "z": z,
            "desvtip_corta": desvtip_corta,
            "vol_ratio": vol_ratio,
            "hora": hora,
        }
    )
    return out


def generate_signals(df_a, df_b, vent, umbral_z, umbral_salida, hora_inicio, hold_max):
    ind = indicators(df_a, df_b, vent, umbral_z, umbral_salida, hora_inicio, hold_max)

    z = ind["z"]
    vol_ratio = ind["vol_ratio"]
    hora = ind["hora"]

    # Ventana horaria propia: [hora_inicio, hora_inicio + 5) en hora del servidor,
    # con envoltura módulo 24.
    horas_ventana = {(hora_inicio + h) % 24 for h in range(5)}
    ventana_horaria = hora.isin(horas_ventana)

    # El spread no debe estar en expansión estructural de volatilidad.
    no_expansion = vol_ratio <= 1.5

    valido = z.notna() & vol_ratio.notna()

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    valido_vals = valido.values
    ventana_vals = ventana_horaria.values
    no_exp_vals = no_expansion.values
    hora_vals = hora.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        hi = hora_vals[i]

        if estado == 0:
            if ventana_vals[i] and no_exp_vals[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barra_entrada = i
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barra_entrada = i

        elif estado == 1:
            barras_en_pos = i - barra_entrada
            if (zi >= -umbral_salida) or (barras_en_pos >= hold_max) or (hi == _FIN_SESION_EUROPEA):
                salidas_largo.iloc[i] = True
                estado = 0

        elif estado == -1:
            barras_en_pos = i - barra_entrada
            if (zi <= umbral_salida) or (barras_en_pos >= hold_max) or (hi == _FIN_SESION_EUROPEA):
                salidas_corto.iloc[i] = True
                estado = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto