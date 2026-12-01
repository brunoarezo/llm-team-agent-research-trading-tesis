import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_londres": (5, 10, "int"),
    "n_barras_apertura": (1, 8, "int"),
    "umbral_d": (0.0002, 0.0025, "float"),
    "hold_bars": (4, 40, "int"),
}


def _ventana_apertura(df, hora_londres, n_barras_apertura):
    idx = df.index
    minutos = idx.hour * 60 + idx.minute
    inicio = hora_londres * 60
    fin = inicio + n_barras_apertura * 15
    es_ventana = (minutos >= inicio) & (minutos < fin)

    ventana = df.loc[es_ventana, ["open", "close", "low"]].copy()
    dia = ventana.index.normalize()

    open_primera = ventana.groupby(dia)["open"].transform("first")
    close_ultima = ventana.groupby(dia)["close"].transform("last")
    low_ventana = ventana.groupby(dia)["low"].transform("min")

    d = close_ultima / open_primera - 1.0

    ultima_barra_ts = ventana.groupby(dia).tail(1).index

    es_ultima_barra = pd.Series(idx.isin(ultima_barra_ts), index=idx)

    d_al_cierre = pd.Series(np.nan, index=idx)
    d_al_cierre.loc[ultima_barra_ts] = d.loc[ultima_barra_ts]

    low_al_cierre = pd.Series(np.nan, index=idx)
    low_al_cierre.loc[ultima_barra_ts] = low_ventana.loc[ultima_barra_ts]

    return d_al_cierre, low_al_cierre, es_ultima_barra


def indicators(df, hora_londres, n_barras_apertura, umbral_d, hold_bars):
    d_al_cierre, low_al_cierre, es_ultima_barra = _ventana_apertura(
        df, hora_londres, n_barras_apertura
    )

    out = pd.DataFrame(index=df.index)
    out["desplazamiento_ventana"] = d_al_cierre.ffill()
    out["minimo_ventana"] = low_al_cierre.ffill()
    out["fin_ventana_apertura"] = es_ultima_barra.astype(int)
    out["umbral_d"] = umbral_d
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_londres, n_barras_apertura, umbral_d, hold_bars):
    d_al_cierre, low_al_cierre, es_ultima_barra = _ventana_apertura(
        df, hora_londres, n_barras_apertura
    )

    d_barra_siguiente = d_al_cierre.shift(1)
    minimo_barra_siguiente = low_al_cierre.ffill().shift(1)
    disparo = es_ultima_barra.shift(1, fill_value=False)

    entradas = disparo & d_barra_siguiente.notna() & (d_barra_siguiente >= umbral_d)

    salidas = pd.Series(False, index=df.index)
    n = len(df)
    close = df["close"].to_numpy()
    entry_positions = np.flatnonzero(entradas.to_numpy())

    for pos in entry_positions:
        umbral_low = minimo_barra_siguiente.iloc[pos]
        limite = min(pos + hold_bars, n - 1)
        salida_pos = limite
        if not np.isnan(umbral_low):
            for j in range(pos + 1, limite + 1):
                if close[j] < umbral_low:
                    salida_pos = j
                    break
        salidas.iloc[salida_pos] = True

    return entradas, salidas