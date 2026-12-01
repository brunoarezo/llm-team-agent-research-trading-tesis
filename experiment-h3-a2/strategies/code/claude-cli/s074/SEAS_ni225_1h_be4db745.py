import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 17, "int"),
    "hold_bars": (12, 26, "int"),
}


def indicators(df, hora_cierre, hold_bars):
    hora = df.index.hour
    es_barra_cierre = (hora == hora_cierre).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["es_barra_cierre"] = es_barra_cierre
    # posicion continua dentro del bloque overnight (0 = barra de entrada,
    # crece 1 en 1 hasta hold_bars en la barra de salida)
    contador = pd.Series(np.nan, index=df.index)
    contador[es_barra_cierre == 1] = 0
    contador = contador.ffill()
    barras_desde_entrada = pd.Series(range(len(df)), index=df.index).astype(float)
    ultimo_marcador = pd.Series(np.where(es_barra_cierre == 1, np.arange(len(df)), np.nan), index=df.index).ffill()
    out["barras_desde_entrada"] = np.arange(len(df)) - ultimo_marcador
    out["hold_bars_objetivo"] = hold_bars
    return out


def generate_signals(df, hora_cierre, hold_bars):
    hora = df.index.hour
    entries = pd.Series(hora == hora_cierre, index=df.index)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = np.where(entries.values, idx_arr, -1)
    # para cada barra, indice de la ultima entrada vista (incluyendo la actual)
    last_entry_idx = pd.Series(entry_idx, index=df.index).replace(-1, np.nan).ffill()

    barras_desde_entrada = idx_arr - last_entry_idx.values
    exits = pd.Series(barras_desde_entrada == hold_bars, index=df.index)
    exits = exits.fillna(False)

    return entries, exits