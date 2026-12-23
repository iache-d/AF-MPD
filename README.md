# Erosión catódica en propulsores AF-MPD

**Modelo cinético, cierre termoiónico y efecto de campos magnéticos HTS**

Ignacio Díaz · Gonzalo Avaria. Departamento de Física, Universidad Técnica Federico Santa María, Chile

---

La vida útil de los propulsores magnetoplasmadinámicos de campo aplicado (AF-MPD) está limitada por la erosión de sus
electrodos. Este repositorio contiene una cadena de modelos para estudiar la del cátodo en un propulsor de argón de
**10 kW** y **222 A**, y para evaluar qué cambia al reforzar el campo magnético con bobinas superconductoras de alta
temperatura (HTS).

**[Abrir el cuaderno](./notebooks/modelo-actual.ipynb)** · **[Todos los resultados](./notebooks/RESULTADOS_v2.md)** ·
**[Póster y animación](./Poster)** (XXV Simposio Chileno de Física, SOCHIFI 2026)

> Hay un manuscrito en preparación. Los resultados de este repositorio son preliminares hasta que se publique.

![Iones de argón en el canal del propulsor, coloreados según dónde terminan](./notebooks/figuras/es/lluvia_iones.gif)

*Una sola corrida de 4000 iones, a modo ilustrativo. Las cifras de abajo son promedios sobre 10 semillas independientes.*

## La cadena de modelos

| Etapa | Qué resuelve |
|---|---|
| **1. Geometría** | Dimensiona los electrodos con una función objetivo fenomenológica, sujeta a límites de densidad de corriente y de esbeltez |
| **2. Modelo cinético** | Sigue iones Ar⁺ como partículas de prueba con el algoritmo de Boris y registra dónde llega cada uno y con qué energía |
| **3. Modelo térmico** | Resuelve la conducción en el cátodo con radiación y la carga iónica. La condición de que la emisión termoiónica sume la corriente del arco fija la temperatura de la punta y la evaporación |

## Resultados principales

Caso base: campo de 0,5 T y temperatura electrónica de 3 eV. Media ± desviación estándar entre semillas.

**Dónde terminan los iones**

| Escape por la tobera | Barril del cátodo | Punta del cátodo | Ánodo | Energía media de impacto |
|---|---|---|---|---|
| 84,1 ± 0,3 % | 9,9 ± 0,4 % | 0,0 % | 5,5 ± 0,3 % | 16,5 ± 0,1 eV |

El 0,5 % restante sigue en vuelo: cada corrida termina cuando queda menos de esa fracción.

**1. En el caso base, la erosión mecánica que causan estos iones queda por debajo de la térmica.** La energía media de impacto
es la mitad del umbral de *sputtering* de argón sobre tungsteno (34 eV). Con tungsteno puro el margen es amplio en todos los
casos evaluados. Con tungsteno toriado no siempre se mantiene: en el más desfavorable (temperatura electrónica de 5 eV, iónica
de 3 eV y corrección de Schottky), el *sputtering* es entre 1,2 y 3,6 veces la evaporación del sustrato con la capa de torio
completa. Aun así, equivale a menos del 2 % de la erosión medida en cátodos toriados por Auweter-Kurtz et al. (1993).

**2. Un campo más intenso protege el barril, pero no enfría la punta.**

| Configuración | Carga iónica sobre el cátodo, relativa al caso base |
|---|---|
| Tobera de 0,5 T (base) | 100 % (7,7 W) |
| Tobera de 5 T | 23 ± 3 % |
| *Cusp* prescrito (0,5 + 1 T) | 124 ± 4 % |

La carga iónica es entre 44 y 94 veces menor que la potencia neta que el arco entrega al cátodo (362 W con tungsteno toriado y
725 W con tungsteno puro, una parte menor de los 10 kW de la descarga), y el cierre termoiónico la compensa: la temperatura de
la punta, que gobierna la evaporación, cambia menos de 2 K. En este modelo, el blindaje del barril no alarga por sí solo la
vida por evaporación. Los 5 T superan lo ensayado hasta ahora en propulsores.

**3. A igual sustrato, la función de trabajo pesa más que el punto de fusión.**

| Emisor | Función de trabajo | Temperatura de la punta | Margen a la fusión | Tiempo en evaporar el 10 % de la masa |
|---|---|---|---|---|
| Tungsteno puro | 4,50 eV | 3585 K | 110 K | ~7 horas |
| Tungsteno toriado | 2,63 eV | 2705 K | 990 K | ~9 años (*) |

(*) Es la evaporación del sustrato de tungsteno con la capa de torio completa. La vida real de ese cátodo la gobierna el
agotamiento del torio, que el modelo no incluye.

El modelo recupera así un criterio de selección ya establecido en la práctica. Las temperaturas tienen una incertidumbre del
orden de 100 K, comparable al margen del tungsteno puro ([detalle](#incertidumbre-de-la-temperatura)).

![Evaporación frente a la temperatura de la punta, con las mediciones de Auweter-Kurtz et al. (1993)](./notebooks/figuras/es/funcion_trabajo.png)

## Qué no incluye el modelo

- Colisiones, campos autoconsistentes y transporte de electrones. **No es un esquema PIC, MHD ni híbrido.**
- El bombardeo de la zona donde se ancla el arco. El área de anclaje es un dato, no un resultado.
- El agotamiento del torio, la eyección de gotas fundidas, el ataque químico y el transitorio de encendido.
- La variación radial de la temperatura dentro del cátodo: la conducción es unidimensional.

### Incertidumbre de la temperatura

La temperatura absoluta de la punta depende de hipótesis que el modelo no resuelve. En el tungsteno puro, cuyo margen a la
fusión es de 110 K:

| Hipótesis | Cambio en la temperatura de la punta |
|---|---|
| Corrección de Schottky, con un campo de 10⁶ a 10⁷ V/m | −28 a −88 K |
| Función de trabajo, ± 0,05 eV | ± 36 K |
| Emisión desde la mitad de la cara de la punta | +79 K |
| Emisión desde un tercio de la cara | +114 K, justo sobre la fusión |

En el tungsteno toriado pesa más la capa de torio: si está incompleta, la punta puede subir varios cientos de kelvin. Todas
las sensibilidades están en las secciones 21 y 25 del cuaderno.

## Cómo ejecutarlo

Requiere Python 3.11 o posterior, con NumPy 2.0 o posterior.

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook modelo-actual.ipynb
```

El repositorio incluye las 749 corridas del modelo cinético en `resultados_semillas.zip`. El cuaderno las descomprime solo la
primera vez y con ellas obtiene todas las tablas y figuras en minutos. Para recalcularlas desde cero, poner
`USAR_CACHE = False` en la sección 1: son varias horas de cómputo, repartidas entre los núcleos disponibles. Las semillas son
fijas (de 1 a 10, y hasta 40 en los casos que lo requieren).

Los resultados publicados aquí se generaron con las versiones que indica el encabezado de `RESULTADOS_v2.md`. Si el cuaderno
avisa que un archivo se generó con otros parámetros, es porque alguno cambió en la sección 1: cada corrida guarda una firma
para no mezclar resultados.

## Estructura

```
notebooks/
  modelo-actual.ipynb        el modelo, ordenado en 25 secciones
  resultados_semillas.zip    las 749 corridas ya calculadas
  RESULTADOS_v2.md           todos los números, escritos por el cuaderno
  impactos_base.csv          destino y energía de cada ion en una corrida del caso base
  figuras/                   figuras en español (es) e inglés (en)
Poster/                      material del póster de SOCHIFI 2026
archivo/                     etapas anteriores del proyecto, con resultados superados
```

## Licencia y contacto

El código se distribuye con la [licencia MIT](./LICENSE): se puede usar y modificar libremente, conservando el aviso de autoría.

Ignacio Díaz, [idiazi@usm.cl](mailto:idiazi@usm.cl)
