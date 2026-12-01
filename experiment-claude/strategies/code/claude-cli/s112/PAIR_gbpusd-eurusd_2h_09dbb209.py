import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "slope_n": (5, 40, "int"),
}


def _compute(df_a, df_b, ventana, entry_z, exit_z, hold_max, slope_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    s = s.loc[df_a.index]

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_safe = desv.replace(0.0, np.nan)
    z = (s - media) / desv_safe

    pendiente = media.diff(slope_n)
    pendiente_abs = pendiente.abs()
    mediana_pendiente_abs = pendiente_abs.expanding(min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente"] = pendiente
    out["pendiente_abs"] = pendiente_abs
    out["mediana_pendiente_abs"] = mediana_pendiente_abs
    out["filtro_deriva"] = pendiente_abs < mediana_pendiente_abs
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, slope_n):
    return _compute(df_a, df_b, ventana, entry_z, exit_z, hold_max, slope_n)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, slope_n):
    data = _compute(df_a, df_b, ventana, entry_z, exit_z, hold_max, slope_n)
    z = data["z"]
    filtro = data["filtro_deriva"].fillna(False)
    n = len(data)

    entradas_largo = pd.Series(False, index=data.index)
    salidas_largo = pd.Series(False, index=data.index)
    entradas_corto = pd.Series(False, index=data.index)
    salidas_corto = pd.Series(False, index=data.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and fi:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (valido and abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (valido and abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto