import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_rango": (1.0, 2.0, "float"),
    "vent_rango": (40, 160, "int"),
    "hora_corte": (14, 18, "int"),
    "margen_tp": (0.5, 2.0, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, umbral_rango, vent_rango, hora_corte, margen_tp, hold_bars):
    idx = df.index
    fecha = pd.Series(idx.date, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    # Mínimo de la sesión anterior (completamente cerrada), aplicado a todas
    # las barras del día en curso.
    min_diario = df["low"].groupby(fecha).min()
    dias = sorted(min_diario.index)
    min_prev_por_dia = {}
    for i, d in enumerate(dias):
        if i == 0:
            min_prev_por_dia[d] = np.nan
        else:
            min_prev_por_dia[d] = min_diario.loc[dias[i - 1]]
    min_prev = fecha.map(min_prev_por_dia)
    min_prev.index = idx

    rango_barra = df["high"] - df["low"]
    rango_medio = rango_barra.rolling(vent_rango, min_periods=vent_rango).mean().shift(1)

    # Proxy de actividad de tics: volumen de la barra vs su mediana histórica
    vol_mediana = df["volume"].rolling(vent_rango, min_periods=vent_rango).median().shift(1)

    barrido = (df["low"] < min_prev) & (df["close"] > min_prev)
    rango_amplio = rango_barra > (umbral_rango * rango_medio)
    actividad_alta = df["volume"] > vol_mediana
    primera_mitad = hora < hora_corte
    primera_mitad.index = idx

    out = pd.DataFrame(index=idx)
    out["min_prev"] = min_prev
    out["rango_barra"] = rango_barra
    out["rango_medio"] = rango_medio
    out["vol_mediana"] = vol_mediana
    out["barrido"] = barrido.astype(float)
    out["rango_amplio"] = rango_amplio.astype(float)
    out["actividad_alta"] = actividad_alta.astype(float)
    out["primera_mitad"] = primera_mitad.astype(float)
    out["tp_nivel"] = min_prev + margen_tp * rango_medio
    return out


def generate_signals(df, umbral_rango, vent_rango, hora_corte, margen_tp, hold_bars):
    ind = indicators(df, umbral_rango, vent_rango, hora_corte, margen_tp, hold_bars)

    condiciones = (
        (ind["barrido"] == 1.0)
        & (ind["rango_amplio"] == 1.0)
        & (ind["actividad_alta"] == 1.0)
        & (ind["primera_mitad"] == 1.0)
        & ind["min_prev"].notna()
        & ind["rango_medio"].notna()
        & ind["vol_mediana"].notna()
    )

    entries = condiciones.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_pos = np.flatnonzero(entries.values)
    low_arr = df["low"].values
    close_arr = df["close"].values
    tp_arr = ind["tp_nivel"].values

    for pos in entry_idx_pos:
        min_entrada = low_arr[pos]
        tp_nivel = tp_arr[pos]
        if np.isnan(tp_nivel):
            continue
        limite = min(pos + hold_bars, n - 1)
        salida_pos = limite  # por defecto: vencimiento de hold_bars
        for j in range(pos + 1, limite + 1):
            if close_arr[j] >= tp_nivel:
                salida_pos = j
                break
            if close_arr[j] < min_entrada:
                salida_pos = j
                break
        exits.iloc[salida_pos] = True

    return entries, exits