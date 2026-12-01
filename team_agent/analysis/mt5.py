"""Qué le pasa a una estrategia aprobada cuando la ejecuta un bróker de verdad.

DE DÓNDE SALE EL DATO
    Cada aprobada se reescribe a mano en MQL5 y se corre en el Strategy Tester
    de MetaTrader 5 en dos etapas (decisions/0059): la primera comprueba que el
    port reproduce el backtest propio, la segunda lo corre contra el símbolo
    real del bróker, con su spread y sus swaps. El resultado queda en un JSON.

POR QUÉ EL JSON SE LEE COMO ARTEFACTO GLOBAL Y NO POR EXPERIMENTO
    El archivo está dentro de `experiment/`, pero sus 15 estrategias no son de
    un solo equipo: 12 son de claude-cli (en `experiment-claude/`) y 3 son de
    kimi —`MEAN_sp500_4h_1e45ee09`, `REVE_sp500_2h_e85640b4` y
    `SEGU_xauusd_4h_38e472ef`, las tres ACTIVE en `experiment/` (decisions/0088).
    Como el archivo cubre estrategias de las dos bases, leerlo por
    directorio no sería solo una atribución equivocada: sería imposible,
    porque ningún directorio las contiene a todas. El equipo sale de la
    columna `strategies.team` de cada base, que es donde está el hecho.

POR QUÉ EL BRÓKER SE MUESTRA POR PRECIO Y NO POR LO REALIZADO
    El JSON trae dos contabilidades de la etapa 2: el P&L reconstruido desde
    los precios (`metricas[k][2]`, cuarta columna de `curva`) y el realizado
    por la cuenta de MT5 con swap y comisión (`metricasBroker`, quinta
    columna). Entre el 2026-09-07 y el 2026-09-10 se mostró el realizado.

    Se volvió al de precios porque el swap del tester no es una medición: MT5
    no tiene historia de swaps y aplica la tarifa nominal de HOY, fija por lote
    y por noche, a los ocho años. Con el nocional por lote a un tercio del
    actual, en 2018 pesa tres veces más que en 2025, y las tasas de 2018-2021
    eran cercanas a cero. Medido sobre 96 corridas, el 56% del swap cobrado cae
    antes de marzo de 2022 y el retorno realizado mediano queda en +41% contra
    +58% solo por corregir el nivel de precio (decisions/0120).

    El realizado sigue en el JSON —`verificar_mt5.py` no cambia— para quien
    quiera la cota superior; la web y la API muestran el de precios, que es la
    misma contabilidad que la etapa 1 y que Python.

POR QUÉ `pasa` NO SE USA
    El JSON trae un campo `pasa` que vale `true` en las 15 entradas, incluida la
    que no ejecuta ni una sola operación. No discrimina nada, así que la
    clasificación se hace comparando Sharpe y contando operaciones.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from team_agent.persistence.db import connect

# Relativas a la carpeta donde vive `experimentos.json`, que es la raíz del repo.
RUTA_RELATIVA = Path("experiment/mt5_resultados.json")
# Las de par corren en otro ciclo y escriben su propio archivo: son dos
# instrumentos por estrategia y no caben en el mismo esquema (decisions/0059).
# Leer solo el primero dejaba las 6 verificadas de par fuera de la web.
RUTA_PARES = Path("experiment/mt5_resultados_par.json")

# Cada métrica del JSON es una tripleta [python, etapa1, etapa2].
PY, E2 = 0, 2

# La curva trae [fecha, python, etapa1, etapa2, bróker realizado]. La quinta
# columna existe desde que el arnés escribe `resultado` (decisions/0113) y
# NO SE MUESTRA: ver `POR QUÉ EL BRÓKER SE MUESTRA POR PRECIO` arriba.
C_PY, C_E2 = 1, 3


def _f(v) -> float | None:
    return None if v is None else float(v)


def _i(v) -> int | None:
    return None if v is None else int(v)


@dataclass
class FilaBroker:
    """Una estrategia verificada, con sus métricas enfrentadas."""

    id: str
    nombre: str
    equipo: str
    simbolo: str
    timeframe: str
    broker_simbolo: str
    # La ventana que cubre esta verificación. Va explícita porque NO es la
    # misma que la del tramo fuera de muestra que la ficha muestra encima: MT5
    # se corre sobre el periodo entero, así que la misma estrategia aparece con
    # dos cifras distintas de "motor propio" en la misma página, y sin decir la
    # ventana eso se lee como una contradicción.
    desde: str | None
    hasta: str | None
    emparejadas: float | None
    veredicto: str          # mejora | empeora | no ejecuta | sin dato
    n_trades_py: int | None
    n_trades_broker: int | None
    # Siempre "precios": P&L reconstruido desde los precios, sin swap ni
    # comisión. El campo se conserva para que la pantalla lo diga y para que
    # una lectura vieja del API no se rompa; la alternativa "realizado" se
    # dejó de mostrar en decisions/0120.
    fuente_broker: str
    # {"sharpe_ratio": {"python": 0.9, "broker": 1.14}, ...}
    metricas: dict[str, dict[str, float | None]]

    @property
    def delta_sharpe(self) -> float | None:
        """Cuánto cambió el Sharpe al pasar al bróker. None si falta un lado."""
        m = self.metricas.get("sharpe_ratio", {})
        py, br = m.get("python"), m.get("broker")
        return None if py is None or br is None else br - py


@dataclass
class Pendiente:
    """Una aprobada que todavía no se llevó a MQL5."""

    id: str
    nombre: str
    equipo: str
    simbolo: str
    timeframe: str


@dataclass
class ResultadosBroker:
    disponible: bool
    verificadas: list[FilaBroker]
    pendientes: list[Pendiente]
    huerfanas: int

    @property
    def resumen(self) -> dict[str, int]:
        v = [f.veredicto for f in self.verificadas]
        return {
            "verificadas": len(self.verificadas),
            "pendientes": len(self.pendientes),
            "mejoran": v.count("mejora"),
            "empeoran": v.count("empeora"),
            "no_ejecutan": v.count("no ejecuta"),
            "sin_dato": v.count("sin dato"),
            "emparejan_100": sum(1 for f in self.verificadas
                                 if f.emparejadas == 1.0),
        }


def _aprobadas(directorios: Iterable[str | Path]) -> dict[str, dict[str, str]]:
    """Las ACTIVE de cada experimento montado, con su equipo y su nombre."""
    out: dict[str, dict[str, str]] = {}
    for d in directorios:
        base = Path(d)
        if not (base / "experiment.db").exists():
            continue
        with connect(base / "experiment.db") as c:
            filas = c.execute(
                "SELECT id, team, name, symbol, timeframe FROM strategies"
                " WHERE status = 'ACTIVE'").fetchall()
        for sid, equipo, nombre, simbolo, tf in filas:
            out[sid] = {"equipo": equipo or "", "nombre": nombre or sid,
                        "simbolo": simbolo or "", "timeframe": tf or ""}
    return out


def _veredicto(n_broker: int | None, py: float | None,
               broker: float | None) -> str:
    # `not n_broker` funde a propósito None y 0 en un mismo caso: el JSON real
    # siempre trae `nE2`, así que None solo pasaría por un archivo corrupto o a
    # mano, no por una corrida que de verdad no ejecutó ninguna operación.
    if not n_broker:                       # None o 0
        return "no ejecuta"
    if py is None or broker is None:
        return "sin dato"
    return "mejora" if broker >= py else "empeora"


def _ruta_de_pares(ruta_json: str | Path, ruta_pares: str | Path | None) -> Path:
    """El archivo de pares que acompaña a `ruta_json`.

    Se DERIVA en vez de tener un valor por defecto propio: con un default fijo,
    pasar solo `ruta_json` —lo que hacen los tests y cualquier lectura de un
    archivo suelto— seguía cargando el de pares del repo y mezclaba resultados
    de dos sitios distintos sin decirlo.
    """
    if ruta_pares is not None:
        return Path(ruta_pares)
    r = Path(ruta_json)
    return r.with_name(f"{r.stem}_par{r.suffix}")


def _cargar(ruta: Path) -> dict | None:
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def resultados_broker(directorios: Iterable[str | Path],
                      ruta_json: str | Path = RUTA_RELATIVA,
                      ruta_pares: str | Path | None = None) -> ResultadosBroker:
    """Lo verificado y lo pendiente, cruzando los JSON con las bases."""
    crudo = _cargar(Path(ruta_json))
    pares = _cargar(_ruta_de_pares(ruta_json, ruta_pares))
    if crudo is not None and pares:
        crudo = {**crudo, **pares}
    elif crudo is None and pares:
        crudo = pares
    if crudo is None:
        # Sin archivo no se sabe qué está pendiente: listar todas las aprobadas
        # como pendientes afirmaría algo que no se comprobó.
        return ResultadosBroker(False, [], [], 0)

    aprobadas = _aprobadas(directorios)
    verificadas: list[FilaBroker] = []
    huerfanas = 0

    for sid, v in crudo.items():
        meta = aprobadas.get(sid)
        if meta is None:
            huerfanas += 1
            continue
        # `metricasBroker` (el realizado) se ignora a propósito: ver la
        # cabecera del módulo y decisions/0120.
        metricas = {
            k: {"python": _f(t[PY]), "broker": _f(t[E2])}
            for k, t in (v.get("metricas") or {}).items() if len(t) > E2
        }
        sharpe = metricas.get("sharpe_ratio", {})
        n_broker = _i(v.get("nE2"))
        # Las fechas salen de la curva, que es donde están: el JSON no guarda
        # la ventana como campo propio.
        fechas = [str(f[0]) for f in (v.get("curva") or []) if f and f[0]]
        verificadas.append(FilaBroker(
            fuente_broker="precios",
            id=sid, nombre=meta["nombre"], equipo=meta["equipo"],
            simbolo=meta["simbolo"], timeframe=meta["timeframe"],
            broker_simbolo=v.get("brokerSimbolo") or meta["simbolo"],
            desde=fechas[0] if fechas else None,
            hasta=fechas[-1] if fechas else None,
            emparejadas=_f(v.get("emparejadas")),
            veredicto=_veredicto(n_broker, sharpe.get("python"),
                                 sharpe.get("broker")),
            n_trades_py=_i(v.get("nPy")), n_trades_broker=n_broker,
            metricas=metricas))

    # Por cuánto cambió el Sharpe, de más a menos. Las que no tienen delta van
    # al final: intercalarlas fingiría una comparación que no existe.
    verificadas.sort(key=lambda f: (f.delta_sharpe is None,
                                    -(f.delta_sharpe or 0.0)))

    vistas = {f.id for f in verificadas}
    pendientes = sorted(
        (Pendiente(sid, m["nombre"], m["equipo"], m["simbolo"], m["timeframe"])
         for sid, m in aprobadas.items() if sid not in vistas),
        key=lambda p: (p.equipo, p.nombre))

    return ResultadosBroker(True, verificadas, pendientes, huerfanas)


def curva_broker(sid: str,
                 ruta_json: str | Path = RUTA_RELATIVA,
                 ruta_pares: str | Path | None = None) -> dict[str, list[dict]]:
    """Las dos series a dibujar, muestreadas en los mismos instantes.

    Se emiten solo las filas donde el bróker tiene valor, y la de Python en esas
    mismas filas: el gráfico empareja por posición, así que dos listas de largo
    distinto pondrían las líneas en escalas de tiempo distintas. Si el bróker no
    tiene ninguna fila —la que no ejecutó ninguna operación— no se devuelve
    tampoco la de Python: dibujarla sola daría un gráfico que parece del bróker.
    """
    vacio: dict[str, list[dict]] = {"broker": [], "python": []}
    v = None
    for ruta in (Path(ruta_json), _ruta_de_pares(ruta_json, ruta_pares)):
        crudo = _cargar(ruta)
        if crudo and crudo.get(sid):
            v = crudo[sid]
            break
    if not v:
        return vacio

    # La cuarta columna, el P&L reconstruido desde precios. La quinta —lo que
    # cobró la cuenta, con el swap de hoy aplicado a 2018— se deja de usar en
    # decisions/0120.
    crudas = v.get("curva") or []
    col = C_E2
    filas = [f for f in crudas
             if len(f) > col and f[C_PY] is not None and f[col] is not None]
    if not filas:
        return vacio

    py0, br0 = float(filas[0][C_PY]), float(filas[0][col])
    if not py0 or not br0:
        return vacio
    return {
        "broker": [{"t": str(f[0]), "v": float(f[col]) / br0} for f in filas],
        "python": [{"t": str(f[0]), "v": float(f[C_PY]) / py0} for f in filas],
    }
