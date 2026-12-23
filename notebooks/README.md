# Cuaderno y resultados

El modelo completo está en **[`modelo-actual.ipynb`](./modelo-actual.ipynb)**. GitHub lo muestra con sus figuras, aunque puede
tardar unos segundos en cargar. Para leer solo los números, ir a **[`RESULTADOS_v2.md`](./RESULTADOS_v2.md)**.

## Archivos

| Archivo | Contenido | ¿Lo escribe el cuaderno? |
|---|---|---|
| `modelo-actual.ipynb` | El modelo, con explicaciones, código y figuras | |
| `resultados_semillas.zip` | Las 749 corridas del modelo cinético, una por configuración y semilla | Sí, sin comprimir, en `resultados_semillas/` |
| `RESULTADOS_v2.md` | Todos los resultados numéricos | Sí |
| `impactos_base.csv` | Destino de los 4000 iones de una corrida del caso base (semilla 1) | Sí |
| `figuras/es/`, `figuras/en/` | Figuras en español y en inglés, en PDF y PNG, y la animación | Sí |

En `impactos_base.csv`, la columna `status` indica dónde terminó cada ion: 0, en vuelo al terminar la corrida; 1, barril del
cátodo; 2, punta del cátodo; 3, escape por la tobera; 4, ánodo; 5, placa base. La posición y la energía de impacto solo
se registran para los que llegan al cátodo (1 y 2); en los demás valen cero.

## Qué hay en cada sección

| Secciones | Tema |
|---|---|
| 0 y 1 | Importaciones y parámetros, con la fuente de cada valor tomado de la literatura |
| 2 y 3 | Geometría de los electrodos y campo magnético de la tobera |
| 4 a 7 | Modelo cinético: integrador, trayectorias, animación y variante con bobinas HTS |
| **8** | **Todo el cómputo largo.** Las demás secciones leen las corridas guardadas |
| 9 a 12 | Convergencia, caso base y efecto de la temperatura electrónica |
| 13 a 15 | Campo más intenso, *cusp* magnético y comparación de topologías |
| 16 y 17 | Sensibilidad al espesor de la vaina y a la forma de la pared del ánodo |
| 18 a 21 | Carga iónica, temperatura del cátodo, evaporación y robustez del cierre térmico |
| 22 | Comparación entre *sputtering* y evaporación |
| 23 a 25 | Verificaciones, resultados consolidados y sensibilidades |

## Cómo ejecutarlo

Instalar primero las dependencias con `pip install -r requirements.txt`, desde la carpeta principal del repositorio. Luego
abrir el cuaderno **desde esta carpeta** y ejecutarlo de arriba hacia abajo. La primera vez descomprime solo las corridas
guardadas, y con ellas obtiene las tablas y figuras en minutos.

- **Para cambiar un parámetro:** todos están en la sección 1. Las corridas guardadas solo valen para los parámetros con que se
  hicieron. Si el cambio afecta la dinámica de los iones, el cuaderno se detiene y avisa, en vez de mezclar resultados.
- **Para recalcular todo:** poner `USAR_CACHE = False` en la sección 1. Son varias horas de cómputo.
- Al ejecutarlo se sobrescriben `RESULTADOS_v2.md`, `impactos_base.csv` y las figuras.

Los supuestos y límites del modelo están en el [README principal](../README.md#qué-no-incluye-el-modelo).
