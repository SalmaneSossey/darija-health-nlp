# Présenter Darija Health NLP

Ouvre les [six cartes en plein écran](cartes-architecture.pdf) pour enregistrer une vidéo de **5 à 6 minutes**. La [version modifiable](cartes-architecture.drawio) s’ouvre dans diagrams.net. Les passages ci-dessous sont écrits à la première personne pour que tu puisses les reprendre avec tes mots.

Pour lire la narration d’un bout à l’autre pendant l’enregistrement, ouvre le [script vidéo complet](script-video.md).

## 1. Vue d’ensemble · 40 s

**À l’écran** — Suis les flèches de Streamlit à FastAPI, puis montre les deux routes.

> J’ai construit un prototype qui traite du texte en darija, en arabe et en français. Il y a deux parcours. Le premier analyse un message pour proposer une orientation de triage. Le second répond à des questions sur les services de santé au Maroc à partir d’un corpus de sources officielles. Streamlit me sert à faire la démo. Ton application peut appeler la même API directement.

[Interface Streamlit](../../frontend/app.py) · [Routes FastAPI](../../backend/app/main.py)

## 2. Triage · 55 s

**À l’écran** — Dans **Triage demo**, utilise le message fictif qui figure sur la carte, `3ndi wje3 f sedri w di9 f nefs`. Affiche le résultat puis montre la même requête dans `/docs` pour voir le JSON.

> Quand je soumets ce message, l’API normalise le texte et garde les chiffres utilisés en Arabizi, comme le 3 de « 3ndi ». Elle cherche des variantes de symptômes dans un dictionnaire. Ici, on voit les identifiants `chest_pain` et `shortness_of_breath`. La spécialité vient du moteur de classification et peut être ajustée grâce aux symptômes. L’urgence suit ses propres règles et cet exemple déclenche `high`. L’API assemble ces résultats avec un motif et une recommandation générique. Cette sortie sert à une démonstration d’orientation.

[Normalisation](../../backend/app/preprocessing.py) · [Extraction des symptômes](../../backend/app/symptom_extractor.py) · [Règles d’urgence](../../backend/app/urgency_rules.py)

## 3. Moteur de spécialité · 50 s

**À l’écran** — Indique l’ordre MARBERT, Rust, Joblib, puis l’heuristique disponible sans modèle.

> J’ai prévu plusieurs moteurs derrière la même route. Le backend cherche d’abord un checkpoint MARBERT utilisable, puis l’extension Rust avec les poids du SVM, puis le pipeline Joblib. En l’absence de modèle chargé, il utilise un indice de spécialité issu des symptômes, ou `General Practice`. C’est pour ça que ton application doit accepter un score de spécialité à `null` et une liste de prédictions vide.

Un ajustement par symptômes peut modifier `predicted_specialty` alors que `specialty_confidence` et `top_predictions` reflètent la sortie brute du modèle. L’ordre de priorité dépend des composants disponibles au chargement.

[Chargeur et ajustement de la spécialité](../../backend/app/model_loader.py) · [Extension Rust](../../rust_inference/src/lib.rs)

## 4. Guidage sourcé · 1 min 10 s

**À l’écran** — Dans **Public health guidance**, choisis **Source passage** et pose la question `kifach nakhod rdv f sbitar 3omomi?`. Montre le passage Mawiidi et son lien. Essaie ensuite `How do I replace a bicycle chain?` pour montrer l’abstention.

> J’ai regroupé des passages sur les rendez-vous, les établissements, l’AMO et les réclamations. La recherche compare des groupes de caractères et garde jusqu’à trois passages qui correspondent à la question. Sans passage pertinent, l’API renvoie `insufficient_evidence`. Le mode extractif affiche le meilleur passage. En mode génératif, le backend transmet la question et les passages retenus au modèle configuré, puis vérifie que les identifiants cités appartiennent à ces passages. On peut ouvrir les sources pour vérifier le contenu de la réponse.

Pour la démo, **Source passage** fonctionne sans clé. Avec Groq, la question et les passages sont envoyés au fournisseur. Le code peut aussi utiliser Ollama si le backend est configuré pour cela.

[Recherche, génération et abstention](../../backend/app/rag.py) · [Corpus de passages](../../backend/app/health_sources.json)

## 5. Données et entraînement · 45 s

**À l’écran** — Montre le trajet de MedQA-MA jusqu’aux artefacts, puis le dossier `src/models/`.

> J’ai préparé des jeux d’entraînement, de validation et de test à partir de MedQA-MA et d’exemples synthétiques. J’ai comparé des modèles classiques avec TF-IDF et un Transformer. Je sélectionne les modèles avec le macro-F1 de validation, qui donne le même poids à chaque classe, et j’évalue ensuite sur le jeu de test. Le modèle classique peut être chargé avec Joblib, et les poids du SVM peuvent aussi être exportés pour Rust. Le backend utilise les fichiers déjà produits.

[Construction du dataset](../../src/data/build_processed_dataset.py) · [Entraînement classique](../../src/models/train_specialty_classifier.py) · [Entraînement Transformer](../../src/models/train_transformer_specialty_classifier.py) · [Export des poids SVM](../../src/models/export_svm_to_rust.py)

## 6. Intégration · 1 min

**À l’écran** — Ouvre `/docs` et exécute une requête avec **Try it out**. Montre le corps JSON, puis les champs que son application peut afficher.

> Pour l’intégrer, tu peux garder ton interface et faire un appel HTTP à FastAPI. Tu envoies `message` à `/predict` pour le triage ou `question` à `/guidance` pour les questions sur les services. Ensuite, ton application décide comment afficher les résultats et les sources. Je te montre une requête complète pour que tu puisses reproduire l’appel dans ton propre projet.

| Route | Entrée | Champs et comportements à prévoir |
| --- | --- | --- |
| `GET /health` | — | `{"status":"ok"}` indique que le service HTTP répond. |
| `POST /predict` | `{"message":"…"}` | `predicted_specialty`, `urgency`, `urgency_reason`, `symptoms`, `recommendation` et `disclaimer`. `specialty_confidence` peut être `null`. |
| `POST /guidance` | `{"question":"…","mode":"extractive"}` | `status` vaut `answered` ou `insufficient_evidence`. Utilise `source_ids` pour sélectionner les citations dans `retrieved`. Le mode `generative` peut renvoyer HTTP 503 si la génération échoue. |
| `GET /docs` | — | Interface interactive pour tester les routes et consulter leurs schémas. |

[Schémas des requêtes et réponses](../../backend/app/schemas.py) · [Configuration Docker Compose](../../docker-compose.yml)

### Commandes de démonstration

Depuis la racine du dépôt, lance `docker compose up --build`. Streamlit répond sur `http://localhost:8501` et la documentation FastAPI sur `http://localhost:8000/docs`. Depuis un conteneur du même réseau Compose, le service est joignable via `http://backend:8000`.

```bash
curl -sS http://localhost:8000/health

curl -sS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"message":"3ndi wje3 f sedri w di9 f nefs"}'

curl -sS http://localhost:8000/guidance \
  -H 'Content-Type: application/json' \
  -d '{"question":"kifach nakhod rdv f sbitar 3omomi?","mode":"extractive"}'
```

Pour retrouver la spécialité d’un modèle donné, partage aussi son artefact dans `models/` et les dépendances correspondantes. Compose monte ce dossier dans le backend. L’image backend actuelle installe les dépendances du Transformer. Le moteur Rust requiert en plus l’extension compilée et les poids JSON. Le mode extractif utilise le corpus livré avec le backend.

[Image backend et dépendances](../../backend/Dockerfile) · [Configuration des moteurs](../../backend/app/model_loader.py)

## Utiliser les cartes dans Eraser

Dans ta **Map**, renomme `View 1` en **Vue d’ensemble**, puis ajoute cinq vues avec le **+** de la barre latérale. Tu peux reproduire les blocs et les flèches à la main à partir du PDF. Dans la vue d’ensemble, attribue **Add link** aux blocs **Triage par NLP**, **Questions sur les services de santé**, **Entraînement hors ligne** et **FastAPI** pour ouvrir les vues correspondantes. Dans la carte Triage, relie **Spécialité** à la vue du moteur. Passe ensuite en **Present** pour l’enregistrement.

[Documentation des vues et des liens dans Maps](https://docs.eraser.io/map-views) · [Mode Present](https://docs.eraser.io/maps)

Pour passer par un **Canvas** Eraser, l’import de fichiers `.drawio` est documenté comme modifiable. Le fichier fourni contient les six cartes sous forme d’onglets dans diagrams.net, où tu peux aussi les éditer directement.

[Import de diagrammes dans un Canvas Eraser](https://docs.eraser.io/import)
