import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "ma_larga": (100, 400, "int"),
    "don_salida": (3, 20, "int"),
}


def indicators(df, don_n, ma_larga, don_salida):
    close = df["close"]

    # Canal de entrada: máximo de los don_n cierres ANTERIORES (excluye la
    # barra actual) -> se calcula sobre close desplazado una barra.
    donchian_entry = close.shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Filtro de régimen: media móvil larga sobre el cierre, sensiblemente
    # más larga que don_n. Usa información disponible hasta la barra actual
    # inclusive (no futura).
    ma_regimen = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    # Canal de salida: mínimo de los don_salida cierres ANTERIORES (excluye
    # la barra actual), sensiblemente más corto que don_n.
    donchian_exit = close.shift(1).rolling(window=don_salida, min_periods=don_salida).min()

    out = pd.DataFrame(
        {
            "donchian_entry_level": donchian_entry,
            "ma_regimen": ma_regimen,
            "donchian_exit_level": donchian_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, ma_larga, don_salida):
    close = df["close"]
    ind = indicators(df, don_n, ma_larga, don_salida)

    ruptura_alcista = close > ind["donchian_entry_level"]
    regimen_alcista = close > ind["ma_regimen"]

    entries = (ruptura_alcista & regimen_alcista).fillna(False)

    exits = (close < ind["donchian_exit_level"]).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits