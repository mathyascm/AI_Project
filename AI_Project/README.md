# Sistema de Recomendación (demo)

Este repositorio contiene una implementación didáctica y ligera de un
sistema de recomendación en `recommendation_system.py` con:

- Filtrado colaborativo basado en ítems (item-based).
- Recomendación basada en contenido (TF-IDF / fallback simple si no hay scikit-learn).

Archivo principal:

- `recommendation_system.py`: funciones reutilizables y un pequeño demo ejecutable.

Requisitos

Instala las dependencias recomendadas (opcional pero mejora resultados):

```bash
python3 -m pip install -r AI_Project/requirements.txt
```

Cómo ejecutar el demo

Desde la raíz del proyecto (donde estás trabajando):

```bash
python3 AI_Project/recommendation_system.py
```

Esto imprimirá recomendaciones de ejemplo para un usuario ficticio.

Uso en código (ejemplo mínimo)

```python
import sys
sys.path.append('AI_Project')  # añade la carpeta al path si ejecutas desde la raíz
from recommendation_system import item_based_recommendations, content_based_recommendations

# prepara tus DataFrames `ratings_df` y `items_df` y llama a las funciones
# ratings_df columnas: ['user_id', 'item_id', 'rating']
# items_df columnas: ['item_id', 'title', 'description']

# ejemplo:
# recs = item_based_recommendations(user_id=100, ratings_df=ratings_df, top_n=5)
```

Siguientes pasos sugeridos

- Añadir tests unitarios con `pytest`.
- Añadir normalización de ratings y manejo de cold-start.
- Si vas a usar este módulo en un proyecto mayor, crea un paquete con `__init__.py`.

Licencia

Usa el código libremente para aprendizaje y experiments.
