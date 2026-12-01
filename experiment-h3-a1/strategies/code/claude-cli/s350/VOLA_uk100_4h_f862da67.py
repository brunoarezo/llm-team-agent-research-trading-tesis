import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (10, 60, "int"),
    "mult_rango": (1.3, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
    "pos_minima_cierre": (0.4, 0.7, "float"),
}


def indicators(df, ventana_rango, mult_rango, hold_bars, pos_minima_cierre):
    rango = df["high"] - df["low"]
    rango_medio = rango.rolling(ventana_rango, min_periods=ventana_rango).mean()

    punto_medio = (df["high"] + df["low"]) / 2.0

    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_seguro

    rango_extremo = rango > (rango_medio * mult_rango)
    cierre_recuperado = pos_cierre > pos_minima_cierre

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["punto_medio"] = punto_medio
    out["pos_cierre"] = pos_cierre
    out["rango_extremo"] = rango_extremo.astype(float)
    out["cierre_recuperado"] = cierre_recuperado.astype(float)

    return out


def generate_signals(df, ventana_rango, mult_rango, hold_bars, pos_minima_cierre):
    ind = indicators(df, ventana_rango, mult_rango, hold_bars, pos_minima_cierre)

    senal_barra = (ind["rango_extremo"] > 0) & (ind["cierre_recuperado"] > 0)
    senal_barra = senal_barra.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    en_posicion = False
    barras_en_posicion = 0
    maximo_senal = np.nan

    for i in range(n):
        if not en_posicion:
            if senal_barra.iloc[i]:
                # La señal se confirma al cierre de la barra i; se entra en
                # la barra siguiente (i+1), sin usar información futura.
                if i + 1 < n:
                    entries.iloc[i + 1] = True
                    en_posicion = True
                    barras_en_posicion = 0
                    maximo_senal = df["high"].iloc[i]
        else:
            barras_en_posicion += 1
            precio_actual = df["close"].iloc[i]
            objetivo_alcanzado = precio_actual > maximo_senal
            tiempo_cumplido = barras_en_posicion >= hold_bars

            if objetivo_alcanzado or tiempo_cumplido:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                maximo_senal = np.nan

    return entries, exits