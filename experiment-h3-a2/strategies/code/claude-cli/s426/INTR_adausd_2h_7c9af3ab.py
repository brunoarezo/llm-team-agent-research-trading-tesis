import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "caida_umbral": (0.005, 0.05, "float"),
    "caida_barras": (2, 6, "int"),
    "hold_barras": (2, 14, "int"),
    "objetivo_pct": (0.01, 0.05, "float"),
}


def indicators(df, hora_entrada, caida_umbral, caida_barras, hold_barras, objetivo_pct):
    close = df["close"]
    volume = df["volume"]

    hora_entrada_int = int(round(hora_entrada)) % 24

    ret_acumulado = close.pct_change(periods=int(round(caida_barras)))

    vol_mediana_60 = volume.rolling(window=60, min_periods=60).median()

    hour_open = df.index.hour
    en_ventana = ((hour_open - hora_entrada_int) % 24) < 2

    out = pd.DataFrame(index=df.index)
    out["ret_acumulado"] = ret_acumulado
    out["vol_mediana_60"] = vol_mediana_60
    out["volumen"] = volume
    out["en_ventana_horaria"] = en_ventana
    return out


def generate_signals(df, hora_entrada, caida_umbral, caida_barras, hold_barras, objetivo_pct):
    ind = indicators(df, hora_entrada, caida_umbral, caida_barras, hold_barras, objetivo_pct)
    close = df["close"]

    caida_barras_i = int(round(caida_barras))
    hold_barras_i = int(round(hold_barras))

    cond_caida = ind["ret_acumulado"] < -abs(caida_umbral)
    cond_volumen_bajo = ind["volumen"] < ind["vol_mediana_60"]
    cond_ventana = ind["en_ventana_horaria"]

    datos_validos = (
        ind["ret_acumulado"].notna()
        & ind["vol_mediana_60"].notna()
    )

    entradas = (cond_ventana & cond_caida & cond_volumen_bajo & datos_validos).fillna(False)
    entradas = entradas.to_numpy(copy=True)

    n = len(df)
    close_vals = close.to_numpy(copy=True)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    precio_entrada = np.nan

    for i in range(n):
        if en_posicion:
            objetivo_alcanzado = close_vals[i] >= precio_entrada * (1.0 + abs(objetivo_pct))
            horizonte_cumplido = (i - barra_entrada) >= hold_barras_i
            if objetivo_alcanzado or horizonte_cumplido:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1
                precio_entrada = np.nan
                continue

        if (not en_posicion) and entradas[i]:
            en_posicion = True
            barra_entrada = i
            precio_entrada = close_vals[i]

    if en_posicion and n > 0:
        salidas[n - 1] = True

    entradas_s = pd.Series(entradas, index=df.index)
    salidas_s = pd.Series(salidas, index=df.index)

    return entradas_s, salidas_s