import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (40, 260, "int"),
    "pendiente_lb": (5, 60, "int"),
    "retroceso_pct": (10, 150, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, ma_larga, pendiente_lb, retroceso_pct, hold_max):
    close = df["close"]
    ma = close.rolling(window=int(ma_larga), min_periods=int(ma_larga)).mean()
    pendiente = ma - ma.shift(int(pendiente_lb))
    umbral_inferior = ma * (1 - retroceso_pct / 10000.0)
    dist_bps = (close - ma) / ma * 10000.0

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["pendiente"] = pendiente
    out["umbral_inferior"] = umbral_inferior
    out["dist_bps"] = dist_bps
    return out


def generate_signals(df, ma_larga, pendiente_lb, retroceso_pct, hold_max):
    close = df["close"]
    ma = close.rolling(window=int(ma_larga), min_periods=int(ma_larga)).mean()
    pendiente = ma - ma.shift(int(pendiente_lb))
    umbral_inferior = ma * (1 - retroceso_pct / 10000.0)

    carry_alcista = pendiente > 0
    debajo_umbral = close < umbral_inferior
    debajo_umbral_prev = debajo_umbral.shift(1).fillna(False)

    # Entrada en el primer cruce hacia abajo del umbral (no reentra cada barra)
    cruce_abajo = debajo_umbral & (~debajo_umbral_prev)
    entries = cruce_abajo & carry_alcista
    entries = entries.fillna(False)

    # Salidas: close vuelve por encima de ma, o pendiente se vuelve negativa
    vuelve_sobre_ma = close > ma
    pendiente_negativa = pendiente < 0
    exits_regimen = (vuelve_sobre_ma | pendiente_negativa).fillna(False)

    # Salida adicional por tiempo máximo en posición (hold_max barras)
    n = len(df)
    exits = exits_regimen.copy()
    entries_idx = np.flatnonzero(entries.to_numpy())
    exits_regimen_arr = exits_regimen.to_numpy()
    exits_arr = exits.to_numpy()

    hold_max_int = int(hold_max)
    for idx in entries_idx:
        # buscar la primera salida por régimen después de idx (barra siguiente)
        limite = min(idx + hold_max_int, n - 1)
        encontrado = False
        for j in range(idx + 1, limite + 1):
            if exits_regimen_arr[j]:
                encontrado = True
                break
        if not encontrado and limite < n:
            exits_arr[limite] = True

    exits = pd.Series(exits_arr, index=df.index).fillna(False)

    return entries, exits