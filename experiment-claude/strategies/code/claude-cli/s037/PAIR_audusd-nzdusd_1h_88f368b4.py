import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 120, "int"),
    "entry_z": (1.0, 2.5, "float"),
    "move_k": (0.5, 2.0, "float"),
    "move_win": (3, 15, "int"),
    "max_bars": (12, 48, "int"),
}


def _spread_z(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std.replace(0, np.nan)
    return spread, media, std, z


def _active_session(index):
    # Ventanas con arbitrajista activo del cruce AUDNZD: Oceanía/Asia
    # temprana (22:00-08:00 UTC) y Londres (07:00-16:00 UTC).
    # Se excluye la tarde americana tardía (16:00-22:00 UTC), donde el
    # cruce cotiza sin contraparte que lo cierre.
    hour = index.hour
    oceania_asia = (hour >= 22) | (hour < 8)
    londres = (hour >= 7) & (hour < 16)
    return oceania_asia | londres


def indicators(df_a, df_b, ventana, entry_z, move_k, move_win, max_bars):
    spread, media, std, z = _spread_z(df_a, df_b, ventana)

    # Movimiento reciente del spread en desviaciones típicas: firma de
    # dislocación por flujo de ejecución (rápido) frente a deriva macro
    # (lenta). Se mide el desplazamiento del propio spread entre el
    # valor actual y el de hace move_win barras, normalizado por la std.
    spread_hace_n = spread.shift(move_win)
    move_size = (spread - spread_hace_n).abs() / std.replace(0, np.nan)

    activa = pd.Series(_active_session(df_a.index), index=df_a.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "move_size": move_size,
            "sesion_activa": activa.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, move_k, move_win, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, move_k, move_win, max_bars)
    z = ind["z"]
    move_size = ind["move_size"]
    sesion_activa = ind["sesion_activa"] > 0.5

    stop_z = 3.0  # repreciación genuina del diferencial, ya no es reversión de flujo
    exit_z = 0.5  # vuelta a la mitad del recorrido, no al centro exacto

    valido = z.notna() & move_size.notna()

    dislocacion_reciente = move_size >= move_k

    entradas_largo = (
        valido & sesion_activa & dislocacion_reciente & (z < -entry_z)
    ).fillna(False)

    entradas_corto = (
        valido & sesion_activa & dislocacion_reciente & (z > entry_z)
    ).fillna(False)

    # Salvaguarda de exclusividad (no deberían solaparse por construcción,
    # ya que z no puede ser simultáneamente < -entry_z y > entry_z).
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    z_vals = z.values
    idx = z.index

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not np.isnan(zi) if zi == zi else False
        zi_valida = not pd.isna(zi)

        # Gestionar posición larga abierta
        if en_largo:
            barras_en_largo += 1
            salir = False
            if zi_valida:
                if zi > -exit_z:
                    salir = True
                elif zi < -stop_z:
                    salir = True
            if not salir and barras_en_largo >= max_bars:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0

        # Gestionar posición corta abierta
        if en_corto:
            barras_en_corto += 1
            salir = False
            if zi_valida:
                if zi < exit_z:
                    salir = True
                elif zi > stop_z:
                    salir = True
            if not salir and barras_en_corto >= max_bars:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_corto = 0

        # Abrir nuevas posiciones (solo si no hay ya una abierta del mismo lado)
        if not en_largo and entradas_largo.iloc[i]:
            en_largo = True
            barras_en_largo = 0
        if not en_corto and entradas_corto.iloc[i]:
            en_corto = True
            barras_en_corto = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto