import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 22, "int"),      # hora del día (bloque de 2h) a partir de la cual se habilita la entrada
    "mom_n": (2, 15, "int"),             # barras de 2h usadas para medir el retorno reciente (filtro anti-desplome)
    "umbral_caida": (0.005, 0.05, "float"),  # caída máxima tolerada en las últimas mom_n barras
    "hold_bars": (2, 20, "int"),         # barras de 2h que se mantiene la posición tras entrar
    "stop_pct": (0.005, 0.05, "float"),  # stop de pérdida máxima desde el precio de entrada
}


def indicators(df, hora_entrada, mom_n, umbral_caida, hold_bars, stop_pct):
    # Valores continuos intermedios sobre los que se construyen las señales.
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)  # lunes=0 ... viernes=4

    # Retorno de las últimas mom_n barras cerradas (usa solo información pasada).
    momentum = df["close"].pct_change(mom_n)

    day_ok = weekday.isin([3.0, 4.0]).astype(float)          # jueves o viernes
    hour_ok = (hour >= float(hora_entrada)).astype(float)
    momentum_ok = (momentum >= -float(umbral_caida)).astype(float)

    out = pd.DataFrame(
        {
            "hour": hour,
            "weekday": weekday,
            "momentum": momentum,
            "day_ok": day_ok,
            "hour_ok": hour_ok,
            "momentum_ok": momentum_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, mom_n, umbral_caida, hold_bars, stop_pct):
    ind = indicators(df, hora_entrada, mom_n, umbral_caida, hold_bars, stop_pct)

    day_ok = ind["day_ok"] > 0.5
    hour_ok = ind["hour_ok"] > 0.5
    momentum_ok = ind["momentum_ok"] > 0.5

    # Ventana de rebalanceo: día objetivo (jueves/viernes) Y hora >= hora_entrada.
    window = day_ok & hour_ok
    # Primera barra de cada ventana (la hora reinicia cada día, así que el flanco
    # ascendente marca el inicio de cada bloque diario que cumple el patrón).
    window_start = window & ~window.shift(1, fill_value=False)

    # Candidato de entrada: primera barra de la ventana Y filtro de momentum.
    raw_entry = window_start & momentum_ok

    close = df["close"].to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    raw_arr = raw_entry.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ret = close[i] / entry_price - 1.0
            # Salida por tiempo fijo (hold_bars) o salida anticipada por stop.
            if bars_in_trade >= hold_bars or ret <= -stop_pct:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if raw_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_in_trade = 0

    # Si queda una posición abierta al final de la serie, se cierra en la última barra.
    if in_position:
        exits[-1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits