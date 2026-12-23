# Archivo: etapas anteriores del proyecto

Este material se conserva para mostrar cómo evolucionó el modelo. **Sus resultados están superados y no deben citarse.** Los
vigentes están en [`notebooks/`](../notebooks).

| Carpeta | Contenido |
|---|---|
| `notebooks/preliminar-fis205.ipynb` | Primera versión del trabajo, con el integrador sobre malla en C++ |
| `notebooks/completo-sin-limpiar.ipynb` | Cuaderno de trabajo de mediados de 2026, con el material exploratorio. Pesa 19 MB: GitHub no lo muestra, hay que descargarlo |
| `preliminar-cpp/` | Módulo C++ (pybind11) de la etapa preliminar |
| `multimedia/` | Animaciones y figuras de esas versiones |

## Qué cambió desde entonces

- **Integrador.** Los campos sobre malla se reemplazaron por campos evaluados analíticamente en la posición de cada ion, y luego
  la expansión paraxial de la bobina, por su campo exacto.
- **Vaina.** El espesor numérico bajó de 1 mm a 0,025 mm, con el que los resultados convergen. La vaina gruesa falseaba la
  energía de impacto y el efecto del campo de 5 T.
- **Fuentes.** Las constantes de emisión, las propiedades del tungsteno y el umbral de *sputtering* (34 eV, no ~30 eV) se
  tomaron de nuevo de las referencias originales. El cuaderno sin limpiar atribuye a Polk un rango medido de temperaturas
  que no se pudo respaldar: esa comparación queda descartada.

## Compilar el módulo C++

Solo hace falta para las secciones 3 y 5 de `preliminar-fis205.ipynb`. Requiere `pybind11`, CMake y un compilador de C++17.

```bash
pip install pybind11
cd preliminar-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

El cuaderno busca el módulo en `preliminar-cpp/build/` y en `preliminar-cpp/build/Release/`. En Windows con MinGW puede hacer
falta declarar el directorio del compilador antes de importarlo: `os.add_dll_directory(r"C:\msys64\ucrt64\bin")`.
