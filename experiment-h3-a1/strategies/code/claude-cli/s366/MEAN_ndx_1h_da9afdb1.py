import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_cierres": (3, 5, "int"),
    "ventana_tendencia": (50, 250, "int"),
    "ventana_corta": (10, 40, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_cierres, ventana_tendencia, ventana_corta, k_banda, hold_max):
    close = df["close"]

    media_tendencia = close.rolling(ventana_tendencia).mean()
    media_corta = close.rolling(ventana_corta).mean()
    desv_corta = close.rolling(ventana_corta).std()
    banda_inferior = media_corta - k_banda * desv_corta

    # Racha de cierres estrictamente descendentes terminando en la barra actual
    down_step = (close < close.shift(1)).astype(int)
    # Reinicia el conteo cada vez que no hay bajada
    grp = (down_step == 0).cumsum()
    racha_bajista = down_step.groupby(grp).cumsum()

    tendencia_intacta = close > media_tendencia
    sobreventa = close < banda_inferior

    out = pd.DataFrame(
        {
            "media_tendencia": media_tendencia,
            "media_corta": media_corta,
            "desv_corta": desv_corta,
            "banda_inferior": banda_inferior,
            "racha_bajista": racha_bajista,
            "tendencia_intacta": tendencia_intacta.astype(float),
            "sobreventa": sobreventa.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_cierres, ventana_tendencia, ventana_corta, k_banda, hold_max):
    ind = indicators(
        df,
        n_cierres=n_cierres,
        ventana_tendencia=ventana_tendencia,
        ventana_corta=ventana_corta,
        k_banda=k_banda,
        hold_max=hold_max,
    )

    close = df["close"]

    racha_ok = ind["racha_bajista"] >= n_cierres
    tendencia_ok = ind["tendencia_intacta"] > 0
    sobreventa_ok = ind["sobreventa"] > 0

    setup = racha_ok & tendencia_ok & sobreventa_ok
    setup = setup.fillna(False)

    # Entrada en la apertura de la barra siguiente a la detección del setup
    entries = setup.shift(1).fillna(False)

    valid = ind["media_corta"].notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    media_corta_arr = ind["media_corta"].to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salida_media = (
                not np.isnan(media_corta_arr[i]) and close_arr[i] > media_corta_arr[i]
            )
            salida_tiempo = bars_in_trade >= hold_max
            if salida_media or salida_tiempo:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits