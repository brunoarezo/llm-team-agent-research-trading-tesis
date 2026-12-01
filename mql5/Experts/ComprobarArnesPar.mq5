//+------------------------------------------------------------------+
//| ComprobarArnesPar.mq5                                            |
//| Smoke test de TesisArnesPar.mqh: que compile y que la superficie |
//| que los ports van a usar sea llamable con estas firmas.          |
//|                                                                  |
//| Nadie mas incluye el arnes de par hasta que existe el primer     |
//| port, asi que sin este archivo un error de sintaxis ahi no       |
//| aparece hasta mucho despues —y aparecerria mezclado con los      |
//| errores del port, que es donde no esta.                          |
//|                                                                  |
//| LO QUE ESTE ARCHIVO NO PUEDE COMPROBAR                           |
//|   Nada que necesite una posicion abierta: el reparto 50/75, la   |
//|   pata huerfana y el giro directo solo ocurren con el tester     |
//|   ejecutando ordenes. Se comprueban donde si son observables:    |
//|                                                                  |
//|   - el reparto, comparando `tamano` del CSV contra el de         |
//|     records_readable en la conciliacion del primer par;          |
//|   - el giro directo, porque un arnes que abriera en el giro      |
//|     produciria una apertura de mas que no emparejaria;           |
//|   - la pata huerfana, por su aviso en las dos filas del CSV.     |
//|                                                                  |
//|   Decirlo aca en vez de fingir que este smoke test los cubre.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

CTesisArnesPar arnes;

int OnInit()
  {
   arnes.Inicio(_Symbol, _Symbol,
                D'2018.01.01 00:00', D'2025.01.01 00:00',
                "comprobar_arnes_par.csv");

   PrintFormat("magico=%I64u", arnes.MagicoDelNombre());

   bool nueva = arnes.BarraNueva();
   PrintFormat("barra_nueva=%s en_ventana=%s abierto=%s spread_largo=%s",
               nueva ? "si" : "no",
               arnes.EnVentana() ? "si" : "no",
               arnes.Abierto() ? "si" : "no",
               arnes.SpreadLargo() ? "si" : "no");

   datetime hora = arnes.HoraDeLaBarra();
   double cierre_b = 0.0;
   bool hay_b = arnes.CierreDeB(hora, cierre_b);
   PrintFormat("hora=%s cierre_b=%s(%.5f) cierre_a=%.5f",
               TimeToString(hora, TIME_DATE | TIME_MINUTES),
               hay_b ? "si" : "no", cierre_b, arnes.CierreDeA(1));

   // Sin posicion abierta, Cerrar tiene que decir que no en vez de tocar nada.
   if(arnes.Cerrar())
     {
      Print("ComprobarArnesPar: Cerrar() sin posicion devolvio verdadero");
      return(INIT_FAILED);
     }

   // AbrirSpread se llama para fijar la firma. Que abra o no depende del
   // contexto: aca solo importa que no rompa.
   bool abrio = arnes.AbrirSpread(true);
   PrintFormat("abrir_spread=%s abierto_despues=%s",
               abrio ? "si" : "no", arnes.Abierto() ? "si" : "no");

   return(INIT_SUCCEEDED);
  }

void OnTick() {}

void OnDeinit(const int razon)
  {
   arnes.Fin();
  }
//+------------------------------------------------------------------+
