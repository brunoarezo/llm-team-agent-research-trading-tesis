import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_deriva": (50, 500, "int"),
    "ventana_z": (10, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 2.0, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df_a, df_b, ventana_deriva, ventana_z, umbral_z, umbral_salida, hold_max):
    # s = log-cociente de precios, sin usar nada futuro: solo close actual de cada pata.
    s = np.log(df_a["close"]) - np.log(df_b["close"])

    # Deriva de medio plazo: media móvil larga del propio log-cociente (ancla no estacionaria).
    media_deriva = s.rolling(window=ventana_deriva).mean()

    # Residuo: lo que queda del spread tras quitarle su deriva de medio plazo.
    r = s - media_deriva

    # Normalización por la volatilidad propia del residuo (ventana corta).
    std_r = r.rolling(window=ventana_z).std()

    # z-score crudo del residuo (se usará desplazado una barra al generar señales).
    z = r / std_r

    out = pd.DataFrame(
        {
            "s": s,
            "media_deriva": media_deriva,
            "r": r,
            "std_r": std_r,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_deriva, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_deriva, ventana_z, umbral_z, umbral_salida, hold_max)

    # Todo lo que se usa para decidir en la barra t debe ser conocido al cierre de t-1.
    z = ind["z"].shift(1)
    z_prev = ind["z"].shift(2)

    cond_long_entry = ((z < -umbral_z) & (z > z_prev)).fillna(False).to_numpy()
    cond_short_entry = ((z > umbral_z) & (z < z_prev)).fillna(False).to_numpy()
    z_vals = z.to_numpy()

    n = len(df_a.index)
    entries_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for t in range(n):
        if pos == 0:
            if cond_long_entry[t]:
                entries_long[t] = True
                pos = 1
                entry_bar = t
            elif cond_short_entry[t]:
                entries_short[t] = True
                pos = -1
                entry_bar = t

        elif pos == 1:
            bars_held = t - entry_bar
            zt = z_vals[t]
            revierte = (zt > -umbral_salida) if not np.isnan(zt) else False
            vencio = bars_held >= hold_max
            giro = cond_short_entry[t]

            if revierte or vencio or giro:
                exits_long[t] = True
                pos = 0
                # El giro directo se ejecuta en la misma barra: primero se cierra el largo
                # y, si corresponde, se abre el corto inverso sin dejar una barra sin salida.
                if giro:
                    entries_short[t] = True
                    pos = -1
                    entry_bar = t

        elif pos == -1:
            bars_held = t - entry_bar
            zt = z_vals[t]
            revierte = (zt < umbral_salida) if not np.isnan(zt) else False
            vencio = bars_held >= hold_max
            giro = cond_long_entry[t]

            if revierte or vencio or giro:
                exits_short[t] = True
                pos = 0
                if giro:
                    entries_long[t] = True
                    pos = 1
                    entry_bar = t

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )