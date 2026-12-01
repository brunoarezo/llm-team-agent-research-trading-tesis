import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "hora_ini": (6, 18, "int"),
}


def _preparar(df_a, df_b, ventana, hora_ini):
    """Alinea ambos marcos, calcula el log-spread, su z-score y el filtro
    de solape horario. Todo se calcula con información hasta la barra t
    (rolling estándar, sin desplazamientos hacia adelante)."""
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    with np.errstate(divide="ignore", invalid="ignore"):
        z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    hora = pd.Series(idx.hour, index=idx)
    fin_ventana = hora_ini + 4
    en_solape = (hora >= hora_ini) & (hora <= fin_ventana)

    return idx, spread, media, desv, z, hora, en_solape


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini):
    idx, spread, media, desv, z, hora, en_solape = _preparar(
        df_a, df_b, ventana, hora_ini
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["hora"] = hora
    out["en_solape"] = en_solape
    out["umbral_entrada_sup"] = entry_z
    out["umbral_entrada_inf"] = -entry_z
    out["umbral_salida"] = exit_z
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, hora_ini)
    idx = ind.index
    z = ind["z"]
    en_solape = ind["en_solape"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    barras_en_pos = 0
    z_prev = np.nan

    z_vals = z.to_numpy()
    solape_vals = en_solape.to_numpy()

    for i in range(len(idx)):
        zt = z_vals[i]
        ventana_ok = bool(solape_vals[i])
        zt_valido = not np.isnan(zt)
        zprev_valido = not np.isnan(z_prev)

        cruce_abajo = zprev_valido and zt_valido and (zt <= -entry_z) and (z_prev > -entry_z)
        cruce_arriba = zprev_valido and zt_valido and (zt >= entry_z) and (z_prev < entry_z)

        if posicion == 0:
            if zt_valido and ventana_ok:
                if cruce_abajo:
                    entradas_largo.iat[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif cruce_arriba:
                    entradas_corto.iat[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            convergio = zt_valido and (abs(zt) <= exit_z)
            forzado = barras_en_pos >= hold_max

            if posicion == 1 and (convergio or forzado):
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (convergio or forzado):
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

        z_prev = zt

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto