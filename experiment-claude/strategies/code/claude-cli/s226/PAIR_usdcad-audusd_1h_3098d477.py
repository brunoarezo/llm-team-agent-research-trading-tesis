import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),        # ventana para media/desviacion del log-spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada (|z| para considerar dislocacion)
    "z_out": (0.1, 1.0, "float"),   # umbral de salida por reversion completada
    "z_stop": (3.0, 7.0, "float"),  # umbral de stop por ampliacion del spread
    "hold_max": (10, 200, "int"),   # barras maximas en la posicion sin revertir
}


def indicators(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max):
    """
    df_a = usdcad, df_b = audusd.
    log-spread = log(usdcad) + log(audusd): ambas patas tienen el USD en
    lados opuestos (usdcad = USD por CAD, audusd = AUD por USD), asi la
    suma cancela el dolar y deja el diferencial estructural CAD-AUD.
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a + log_b

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    # filtro de liquidez: la vol del spread actual debe superar su mediana
    # historica (causal, expanding, solo usa datos hasta la barra actual)
    vol_mediana = desviacion.expanding(min_periods=z_n).median()
    liquidez_ok = desviacion > vol_mediana

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_mediana": vol_mediana,
            "liquidez_ok": liquidez_ok.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["z"]
    liquidez_ok = ind["liquidez_ok"]

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_i = -1

    for i in range(n):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue

        liq = bool(liquidez_ok.iloc[i]) if not pd.isna(liquidez_ok.iloc[i]) else False

        if position == 0:
            if liq and zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                entry_i = i
            elif liq and zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            bars_held = i - entry_i
            if abs(zi) >= z_stop:
                salidas_largo.iloc[i] = True
                position = 0
            elif abs(zi) <= z_out:
                salidas_largo.iloc[i] = True
                position = 0
            elif bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0

        elif position == -1:
            bars_held = i - entry_i
            if abs(zi) >= z_stop:
                salidas_corto.iloc[i] = True
                position = 0
            elif abs(zi) <= z_out:
                salidas_corto.iloc[i] = True
                position = 0
            elif bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto