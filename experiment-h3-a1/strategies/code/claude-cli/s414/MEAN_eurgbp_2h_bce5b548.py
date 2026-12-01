import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent_ancla": (40, 500, "int"),
    "z_entrada": (0.8, 3.0, "float"),
    "vent_regimen": (300, 2000, "int"),
    "banda_regimen": (1.5, 6.0, "float"),
    "max_barras": (4, 60, "int"),
}

# Constantes internas (no son parámetros libres: no escalan posición ni
# alteran la lógica de forma independiente, forman parte fija de la regla
# de salida descrita en la idea).
_Z_SALIDA = 0.3
_Z_STOP = 4.0


def indicators(df, vent_ancla, z_entrada, vent_regimen, banda_regimen, max_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    p = np.log(close)

    # Ancla: relación euro-libra vigente, desplazada una barra para no usar
    # información de la barra actual.
    ancla = p.rolling(window=vent_ancla, min_periods=vent_ancla).mean().shift(1)
    sigma = p.rolling(window=vent_ancla, min_periods=vent_ancla).std().shift(1)

    d = p - ancla
    z = d / sigma

    # Retorno de la última barra cerrada y posición del cierre en su rango.
    ret_barra = close.pct_change()
    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    # Régimen de reversión: distancia de p a su media larga, desplazada.
    media_regimen = p.rolling(window=vent_regimen, min_periods=vent_regimen).mean().shift(1)
    sigma_regimen = p.rolling(window=vent_regimen, min_periods=vent_regimen).std().shift(1)
    dist_regimen = (p - media_regimen).abs() / sigma_regimen

    out = pd.DataFrame(index=df.index)
    out["p"] = p
    out["ancla"] = ancla
    out["sigma"] = sigma
    out["d"] = d
    out["z"] = z
    out["ret_barra"] = ret_barra
    out["pos_en_rango"] = pos_en_rango
    out["media_regimen"] = media_regimen
    out["sigma_regimen"] = sigma_regimen
    out["dist_regimen"] = dist_regimen
    out["banda_regimen_lim"] = banda_regimen
    out["z_entrada_lim"] = -z_entrada
    out["max_barras"] = max_barras

    return out


def generate_signals(df, vent_ancla, z_entrada, vent_regimen, banda_regimen, max_barras):
    ind = indicators(
        df,
        vent_ancla=vent_ancla,
        z_entrada=z_entrada,
        vent_regimen=vent_regimen,
        banda_regimen=banda_regimen,
        max_barras=max_barras,
    )

    z = ind["z"]
    ret_barra = ind["ret_barra"]
    pos_en_rango = ind["pos_en_rango"]
    dist_regimen = ind["dist_regimen"]

    cond_z = z <= -z_entrada
    cond_residuo_fresco = (ret_barra < 0) & (pos_en_rango <= (1.0 / 3.0))
    cond_regimen = dist_regimen <= banda_regimen

    entradas_raw = (cond_z & cond_residuo_fresco & cond_regimen).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    z_vals = z.values
    entradas_vals = entradas_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            z_i = z_vals[i]
            salida = False
            if not np.isnan(z_i):
                if z_i >= -_Z_SALIDA:
                    salida = True
                elif z_i <= -_Z_STOP:
                    salida = True
            if barras_en_pos >= max_barras:
                salida = True
            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0

    return entries, exits