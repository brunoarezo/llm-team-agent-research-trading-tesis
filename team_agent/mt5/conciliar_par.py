"""Emparejamiento de aperturas de par contra el motor propio.

Fuente: decisions/0059 (las dos etapas), 0098 (una operación es una apertura) y
el diseño `docs/superpowers/specs/2026-09-07-pares-en-mt5-design.md`.

POR QUÉ NO SIRVE `conciliar.py`
    Su tipo `Operacion` es de una sola pata. Una operación de par son DOS
    apuntes abiertos a la vez, y desde decisions/0098 ganar significa que la
    suma de los dos sea positiva, no que uno lo sea.

    `conciliar.py` no se toca: lo usan los 35 ports de un instrumento ya
    verificados y su batería de tests.

LA DIRECCIÓN ENTRA EN LA CLAVE, Y ESA ES LA DECISIÓN IMPORTANTE
    Un par tiene dos errores de signo posibles, y cada uno se caza distinto:

      · invertir las DOS patas —comprar B y vender A— produce exactamente las
        mismas barras de entrada y salida. Si la clave fuese solo la barra,
        pasaría la puerta al 100% siendo otra estrategia. Por eso la clave
        lleva la dirección del spread;

      · abrir las dos patas al MISMO lado no es un spread. Eso no se detecta
        con la clave, así que se comprueba aparte: `patas_opuestas`. Una
        apertura malformada impide pasar aunque empareje.

CUÁL ES A Y CUÁL ES B
    Lo fija el identificador de la estrategia, no una convención: en
    `PAIR_audjpy-gbpjpy_4h_eb7f136f`, A es `audjpy`. Es el mismo orden con el
    que `run_pair_backtest` recibe los marcos, así que invertirlo invertiría la
    estrategia entera.

    La dirección del spread se DERIVA de la pata A y no se guarda como dato
    aparte, para que no puedan contradecirse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from team_agent.mt5.conciliar import _barra_anterior, _barra_siguiente

# La puerta de decisions/0059, medida sobre aperturas y no sobre apuntes.
UMBRAL_EMPAREJADAS = 0.99
UMBRAL_SALIDA = 0.99
UMBRAL_HUERFANAS_MT5 = 0.01


@dataclass(frozen=True)
class Pata:
    """Una de las dos patas de una apertura."""

    symbol: str
    direccion: str  # "largo" | "corto"
    precio_entrada: float
    precio_salida: float | None
    tamano: float


@dataclass(frozen=True)
class Apertura:
    """Una operación de par: dos patas abiertas y cerradas a la vez."""

    n: int
    pata_a: Pata
    pata_b: Pata
    barra_senal_entrada: pd.Timestamp
    barra_ejecucion_entrada: pd.Timestamp
    barra_senal_salida: pd.Timestamp | None
    barra_ejecucion_salida: pd.Timestamp | None
    # Vacío = las dos patas se ejecutaron como se pidió. Con contenido, la
    # apertura llegó incompleta y no se empareja (ver el arnés de pares).
    aviso: str = ""

    @property
    def direccion_spread(self) -> str:
        """La marca la pata A: A larga es spread largo."""
        return self.pata_a.direccion

    @property
    def patas_opuestas(self) -> bool:
        """Un spread compra una pata y vende la otra. Si no, está malformada."""
        return self.pata_a.direccion != self.pata_b.direccion

    @property
    def clave(self) -> tuple:
        return (self.barra_senal_entrada, self.direccion_spread)

    @classmethod
    def desde_vectorbt(cls, filas: pd.DataFrame, indice: pd.DatetimeIndex) -> "Apertura":
        """Construye desde las DOS filas de `records_readable` de una apertura.

        Las filas llegan agrupadas por `Entry Timestamp`, que es la agrupación
        que fijó decisions/0098. `Column` vale 'A' o 'B'.

        VectorBT estampa la barra que GENERÓ la señal —el precio pagado ya es el
        de la siguiente, como advierte `backtesting/engine.py`—, así que aquí se
        avanza para obtener la barra de ejecución.
        """

        def _pata(letra: str) -> Pata:
            sub = filas[filas["Column"] == letra]
            if sub.empty:
                raise ValueError(
                    f"la apertura no trae la pata {letra!r}: llegaron "
                    f"{sorted(filas['Column'].astype(str).unique())}"
                )
            f = sub.iloc[0]
            salida = f["Avg Exit Price"]
            return Pata(
                symbol=letra,
                direccion="largo" if f["Direction"] == "Long" else "corto",
                precio_entrada=float(f["Avg Entry Price"]),
                precio_salida=float(salida) if pd.notna(salida) else None,
                tamano=float(f["Size"]),
            )

        primera = filas.iloc[0]
        entrada = primera["Entry Timestamp"]
        salida = primera["Exit Timestamp"]
        cerrada = pd.notna(salida)

        return cls(
            n=int(primera["Exit Trade Id"]),
            pata_a=_pata("A"),
            pata_b=_pata("B"),
            barra_senal_entrada=entrada,
            barra_ejecucion_entrada=_barra_siguiente(entrada, indice),
            barra_senal_salida=salida if cerrada else None,
            barra_ejecucion_salida=_barra_siguiente(salida, indice) if cerrada else None,
        )


    @classmethod
    def desde_ejecucion(
        cls,
        filas: pd.DataFrame,
        indice: pd.DatetimeIndex,
        simbolo_a: str,
        simbolo_b: str,
    ) -> "Apertura":
        """Construye desde las DOS filas del CSV del arnés de par.

        Es el espejo de `desde_vectorbt` y va en sentido contrario: MT5 estampa
        la barra en la que la orden se EJECUTÓ, así que la barra de señal es la
        anterior. Emparejar sin retroceder compararía la ejecución de MT5 contra
        la señal de Python y no coincidiría ni una.

        La pata se identifica por su símbolo, no por el orden de las filas: el
        arnés escribe A y luego B, pero depender de ese orden convertiría un
        cambio de escritura en un cruce de patas silencioso.
        """

        def _pata(simbolo: str, letra: str) -> Pata:
            sub = filas[filas["simbolo"] == simbolo]
            if sub.empty:
                raise ValueError(
                    f"la apertura no trae la pata {simbolo!r}: llegaron "
                    f"{sorted(filas['simbolo'].astype(str).unique())}"
                )
            f = sub.iloc[0]
            salida = f["precio_salida"]
            return Pata(
                symbol=letra,
                direccion=str(f["direccion"]),
                precio_entrada=float(f["precio_entrada"]),
                # El arnés escribe 0 cuando la pata no llegó a cerrarse; un 0 se
                # tomaría por precio y daría un resultado enorme y falso.
                precio_salida=(float(salida)
                               if pd.notna(salida) and float(salida) > 0.0
                               else None),
                tamano=float(f["tamano"]),
            )

        primera = filas.iloc[0]
        entrada = pd.Timestamp(primera["barra_ejecucion_entrada"])
        salida = pd.Timestamp(primera["barra_ejecucion_salida"])
        pata_a = _pata(simbolo_a, "A")
        pata_b = _pata(simbolo_b, "B")
        cerrada = pata_a.precio_salida is not None and pata_b.precio_salida is not None

        avisos = [str(v) for v in filas["aviso"].tolist()
                  if pd.notna(v) and str(v).strip()]

        return cls(
            n=int(primera["apertura"]),
            pata_a=pata_a,
            pata_b=pata_b,
            barra_senal_entrada=_barra_anterior(entrada, indice),
            barra_ejecucion_entrada=entrada,
            barra_senal_salida=_barra_anterior(salida, indice) if cerrada else None,
            barra_ejecucion_salida=salida if cerrada else None,
            aviso=avisos[0] if avisos else "",
        )


@dataclass(frozen=True)
class ConciliacionPar:
    emparejadas: list[tuple[Apertura, Apertura]]
    huerfanas_python: list[Apertura]
    huerfanas_mt5: list[Apertura]
    malformadas: list[Apertura] = field(default_factory=list)
    pct_emparejadas: float = 0.0
    pct_salida_coincide: float = 0.0

    @property
    def pct_huerfanas_mt5(self) -> float:
        total = len(self.emparejadas) + len(self.huerfanas_mt5)
        return len(self.huerfanas_mt5) / total if total else 0.0

    @property
    def pasa_la_puerta(self) -> bool:
        # Una malformada veta sin importar los porcentajes: significa que el
        # port abre las dos patas al mismo lado, que no es un spread.
        if not self.emparejadas or self.malformadas:
            return False
        return (
            self.pct_emparejadas >= UMBRAL_EMPAREJADAS
            and self.pct_salida_coincide >= UMBRAL_SALIDA
            and self.pct_huerfanas_mt5 <= UMBRAL_HUERFANAS_MT5
        )


def conciliar_par(
    python: list[Apertura],
    mt5: list[Apertura],
    indice: pd.DatetimeIndex,
) -> ConciliacionPar:
    """Empareja aperturas por barra de señal y dirección del spread."""
    malformadas = [a for a in list(python) + list(mt5) if not a.patas_opuestas]

    pendientes: dict[tuple, list[Apertura]] = {}
    for a in mt5:
        pendientes.setdefault(a.clave, []).append(a)

    emparejadas: list[tuple[Apertura, Apertura]] = []
    huerfanas_python: list[Apertura] = []

    for a in python:
        candidatas = pendientes.get(a.clave)
        if candidatas:
            emparejadas.append((a, candidatas.pop(0)))
        else:
            huerfanas_python.append(a)

    huerfanas_mt5 = [a for restantes in pendientes.values() for a in restantes]

    pct = len(emparejadas) / len(python) if python else 0.0
    salidas_ok = sum(
        1 for a, b in emparejadas if a.barra_senal_salida == b.barra_senal_salida
    )
    pct_salida = salidas_ok / len(emparejadas) if emparejadas else 0.0

    return ConciliacionPar(
        emparejadas=emparejadas,
        huerfanas_python=huerfanas_python,
        huerfanas_mt5=huerfanas_mt5,
        malformadas=malformadas,
        pct_emparejadas=pct,
        pct_salida_coincide=pct_salida,
    )
