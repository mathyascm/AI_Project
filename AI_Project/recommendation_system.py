"""
recommendation_system.py

Implementación simple y didáctica de un sistema de recomendación
(filtrado colaborativo basado en ítems y método basado en contenido).

Funciones principales:
- build_user_item_matrix(ratings_df)
- item_based_recommendations(user_id, ratings_df, top_n=5)
- content_based_recommendations(user_id, ratings_df, items_df, top_n=5)

El archivo incluye un pequeño demo ejecutable cuando se corre como
script: crea datasets de ejemplo y muestra recomendaciones.

El código intenta usar scikit-learn para las medidas de similitud. Si
no está disponible, usa implementaciones sencillas con numpy.

Docstrings y comentarios en español para facilitar su comprensión.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

try:
	from sklearn.metrics.pairwise import cosine_similarity
	from sklearn.feature_extraction.text import TfidfVectorizer
	SKLEARN_AVAILABLE = True
except Exception:
	# Fallbacks si sklearn no está instalado
	SKLEARN_AVAILABLE = False


def build_user_item_matrix(ratings_df: pd.DataFrame) -> pd.DataFrame:
	"""Construye la matriz usuario x ítem a partir de un DataFrame de ratings.

	ratings_df debe tener columnas: ['user_id', 'item_id', 'rating']

	Devuelve un DataFrame donde las filas son usuarios y las columnas items.
	Valores faltantes se rellenan con 0 (no calificado).
	"""
	matrix = ratings_df.pivot_table(index="user_id", columns="item_id", values="rating", fill_value=0)
	return matrix


def _cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
	"""Calcula la matriz de similitud coseno entre filas de X.

	Si sklearn está disponible, lo usa; si no, usa numpy puro.
	"""
	if SKLEARN_AVAILABLE:
		return cosine_similarity(X)

	# numpy fallback
	# normalizar filas
	norms = np.linalg.norm(X, axis=1, keepdims=True)
	norms[norms == 0] = 1.0
	Xn = X / norms
	return float(np.dot(Xn, Xn.T)) if Xn.size == 0 else Xn.dot(Xn.T)


def item_similarity_matrix(ratings_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
	"""Devuelve la matriz de similitud entre items y la matriz item-feature.

	Construye la matriz ítem x usuarios (traspuesta de user-item) y
	calcula la similitud coseno entre ítems.
	"""
	user_item = build_user_item_matrix(ratings_df)
	# items como filas
	item_user = user_item.T
	X = item_user.values.astype(float)
	if SKLEARN_AVAILABLE:
		sim = cosine_similarity(X)
	else:
		# cálculo manual de similitud coseno entre filas
		norms = np.linalg.norm(X, axis=1, keepdims=True)
		norms[norms == 0] = 1.0
		Xn = X / norms
		sim = Xn.dot(Xn.T)

	sim_df = pd.DataFrame(sim, index=item_user.index, columns=item_user.index)
	return sim_df, item_user


def item_based_recommendations(user_id: int, ratings_df: pd.DataFrame, top_n: int = 5) -> List[Tuple[int, float]]:
	"""Recomienda ítems para `user_id` usando filtrado colaborativo basado en ítems.

	Retorna una lista de tuplas (item_id, score) ordenadas por score descendente.
	"""
	sim_df, item_user = item_similarity_matrix(ratings_df)
	if user_id not in ratings_df["user_id"].unique():
		return []

	user_ratings = ratings_df[ratings_df["user_id"] == user_id].set_index("item_id")["rating"]

	# Score por ítem: suma(similaridad * rating_del_usuario_sobre_items_que_califico)
	scores = {}
	for item in sim_df.columns:
		if item in user_ratings.index:
			continue  # no recomendar items ya calificados
		# similaridades con items que el usuario calificó
		sims = sim_df.loc[item, user_ratings.index].values
		weights = user_ratings.values
		if sims.sum() == 0:
			score = 0.0
		else:
			score = float(np.dot(sims, weights) / (np.abs(sims).sum() + 1e-9))
		scores[item] = score

	ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
	return ranked[:top_n]


def content_based_recommendations(user_id: int, ratings_df: pd.DataFrame, items_df: pd.DataFrame, top_n: int = 5) -> List[Tuple[int, float]]:
	"""Recomienda ítems usando un perfil de usuario sobre descripciones (TF-IDF).

	items_df debe contener: ['item_id', 'title', 'description']
	"""
	# Merge y preparar data
	merged = items_df.set_index("item_id")
	if user_id not in ratings_df["user_id"].unique():
		return []

	user_ratings = ratings_df[ratings_df["user_id"] == user_id].set_index("item_id")["rating"]

	# Vectorizar descripciones
	corpus = merged["description"].fillna("").astype(str).tolist()
	item_ids = merged.index.tolist()

	if SKLEARN_AVAILABLE:
		vec = TfidfVectorizer(stop_words="english")
		tfidf = vec.fit_transform(corpus)
		# construir perfil de usuario como promedio ponderado por rating
		weights = np.array([user_ratings.get(i, 0.0) for i in item_ids])
		if weights.sum() == 0:
			user_profile = np.zeros((tfidf.shape[1],), dtype=float)
		else:
			user_profile = (weights @ tfidf.toarray()) / (weights.sum())

		sims = cosine_similarity(tfidf, user_profile.reshape(1, -1)).ravel()
		# excluir items ya calificados
		results = []
		for idx, iid in enumerate(item_ids):
			if iid in user_ratings.index:
				continue
			results.append((iid, float(sims[idx])))

		results.sort(key=lambda x: x[1], reverse=True)
		return results[:top_n]

	# Fallback simple si no hay sklearn: usar bag-of-words naive
	# Tokenizar y construir vectores por conteo
	tokenized = [d.lower().split() for d in corpus]
	vocab = {}
	for doc in tokenized:
		for w in doc:
			vocab.setdefault(w, len(vocab))

	vectors = np.zeros((len(tokenized), len(vocab)), dtype=float)
	for i, doc in enumerate(tokenized):
		for w in doc:
			vectors[i, vocab[w]] += 1.0

	# perfil de usuario ponderado
	weights = np.array([user_ratings.get(i, 0.0) for i in item_ids])
	if weights.sum() == 0:
		user_profile = np.zeros((vectors.shape[1],), dtype=float)
	else:
		user_profile = (weights @ vectors) / (weights.sum())

	# similitud coseno manual
	def cos_sim(a, b):
		na = np.linalg.norm(a)
		nb = np.linalg.norm(b)
		if na == 0 or nb == 0:
			return 0.0
		return float(np.dot(a, b) / (na * nb))

	results = []
	for idx, iid in enumerate(item_ids):
		if iid in user_ratings.index:
			continue
		s = cos_sim(vectors[idx], user_profile)
		results.append((iid, s))

	results.sort(key=lambda x: x[1], reverse=True)
	return results[:top_n]


def _demo():
	"""Demo simple: crea un pequeño dataset y muestra recomendaciones."""
	items = [
		{"item_id": 1, "title": "Película A", "description": "acción aventura héroes"},
		{"item_id": 2, "title": "Película B", "description": "drama romance emotiva"},
		{"item_id": 3, "title": "Película C", "description": "comedia ligera familiar"},
		{"item_id": 4, "title": "Película D", "description": "acción thriller con suspenso"},
		{"item_id": 5, "title": "Película E", "description": "documental naturaleza ciencia"},
	]

	ratings = [
		{"user_id": 100, "item_id": 1, "rating": 5},
		{"user_id": 100, "item_id": 3, "rating": 3},
		{"user_id": 101, "item_id": 2, "rating": 4},
		{"user_id": 101, "item_id": 5, "rating": 2},
		{"user_id": 102, "item_id": 4, "rating": 5},
	]

	items_df = pd.DataFrame(items)
	ratings_df = pd.DataFrame(ratings)

	uid = 100
	print(f"Recomendaciones (filtrado colaborativo) para usuario {uid}:")
	recs = item_based_recommendations(uid, ratings_df, top_n=5)
	for iid, score in recs:
		title = items_df.set_index("item_id").loc[iid, "title"]
		print(f"  {iid} - {title}: {score:.4f}")

	print("\nRecomendaciones (basado en contenido):")
	crecs = content_based_recommendations(uid, ratings_df, items_df, top_n=5)
	for iid, score in crecs:
		title = items_df.set_index("item_id").loc[iid, "title"]
		print(f"  {iid} - {title}: {score:.4f}")


if __name__ == "__main__":
	_demo()

