import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 23, "int"),
    "vol_window": (20, 150, "int"),
    "hold_bars": (1, 6, "int"),
    "take_mult": (0.5, 3.0, "float"),
}


def indicators(df, hora_cierre, vol_window, hold_bars, take_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango de cada barra (volatilidad intrabarra), solo info presente/pasada.
    rango = high - low

    # Mediana de rango de las ultimas vol_window barras (ventana causal, sin centrar).
    mediana_rango = rango.rolling(window=vol_window, min_periods=vol_window).median()

    # Retorno de la semana ya cerrada: cierre actual vs cierre de la misma hora
    # hace exactamente una semana (168 barras de 1h atras). Solo usa pasado.
    weekly_return = close / close.shift(168) - 1.0

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "rango": rango,
            "mediana_rango": mediana_rango,
            "weekly_return": weekly_return,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, vol_window, hold_bars, take_mult):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, hora_cierre, vol_window, hold_bars, take_mult)
    rango = ind["rango"].to_numpy()
    mediana_rango = ind["mediana_rango"].to_numpy()
    weekly_return = ind["weekly_return"].to_numpy()
    dow = ind["dow"].to_numpy()
    hour = ind["hour"].to_numpy()
    close = df["close"].to_numpy()

    in_position = False
    entry_price = np.nan
    monday_found = False
    bars_since_monday = 0

    for i in range(n):
        if not in_position:
            # Candidata: ultima barra completa del viernes a la hora de cierre declarada.
            if dow[i] == 4 and hour[i] == hora_cierre:
                mr = mediana_rango[i]
                wr = weekly_return[i]

                cond_semana_negativa = (not np.isnan(wr)) and wr < 0.0
                cond_libro_fino = (not np.isnan(mr)) and rango[i] < mr

                if cond_semana_negativa or cond_libro_fino:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close[i]
                    monday_found = False
                    bars_since_monday = 0
        else:
            # Contar barras desde la reapertura del lunes (primer lunes ya cerrado).
            if not monday_found:
                if dow[i] == 0:
                    monday_found = True
                    bars_since_monday = 1
            else:
                bars_since_monday += 1

            # Salida anticipada por objetivo de ganancia (en unidades de precio,
            # comparado contra take_mult veces el rango mediano reciente).
            mr_i = mediana_rango[i]
            cum_move = close[i] - entry_price
            take_hit = (not np.isnan(mr_i)) and (cum_move > take_mult * mr_i)

            # Salida por tiempo: barra numero hold_bars desde la reapertura del lunes.
            hold_hit = monday_found and (bars_since_monday >= hold_bars)

            if take_hit or hold_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                monday_found = False
                bars_since_monday = 0

    return entries, exits