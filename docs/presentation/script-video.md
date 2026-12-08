# Script vidéo Darija Health NLP

Texte à lire en **5 à 6 minutes**, avec les [six cartes en plein écran](cartes-architecture.pdf). Les indications en italique sont les actions à l’écran. Prépare Streamlit et la page `/docs` dans deux onglets. [Requêtes de démo](trame-video.md#commandes-de-démonstration)

## 0:00 · Carte 1 · Vue d’ensemble

*Affiche la carte et suis les flèches de Streamlit vers FastAPI.*

Salut ! Je te montre comment j’ai construit Darija Health NLP et comment tu peux brancher ton application dessus.

Le point de départ, c’est qu’au Maroc, on peut écrire une même demande en darija avec des chiffres, en arabe, en français, ou en mélangeant les trois. J’ai construit un prototype qui prend ces messages en entrée. Il a deux fonctions. La première propose une orientation à partir d’un message qui décrit des symptômes. La deuxième répond à des questions sur les services de santé à partir de sources officielles.

Ici, Streamlit, c’est l’interface de démo. Les traitements passent par FastAPI. Commençons avec un message pour voir ce qui se passe derrière.

## 0:45 · Carte 2 · Triage

*Montre la carte, puis ouvre **Triage demo** et soumets le message fictif `3ndi wje3 f sedri w di9 f nefs`.*

J’envoie ce message fictif en darija. Le backend commence par normaliser le texte. Par exemple, il harmonise certaines lettres arabes et les espaces, tout en gardant le chiffre trois de « 3ndi ».

Ensuite, un dictionnaire associe différentes formulations à des identifiants communs. Ici, il retrouve les deux symptômes affichés à l’écran. À partir de là, le backend fait deux calculs. Le moteur propose une spécialité, et des règles déterminent séparément le niveau d’urgence. Cet exemple renvoie « high ». Le JSON contient aussi le motif de l’urgence et une recommandation générique. Je présente ce résultat comme une orientation expérimentale.

Je reviens sur le moteur de spécialité, parce que son résultat dépend de ce qu’on installe.

## 1:45 · Carte 3 · Moteur de spécialité

*Pointe MARBERT, Rust, Joblib et l’heuristique dans cet ordre.*

Au démarrage, le backend cherche d’abord à charger MARBERT. Si ses fichiers ou ses dépendances sont absents, il essaie le moteur Rust avec les poids du SVM, puis le modèle Joblib. Si aucun modèle n’est chargé, il choisit une spécialité à partir des symptômes reconnus quand c’est possible. Sinon, il renvoie médecine générale.

Pour ton application, l’intérêt est que la requête garde le même format avec tous ces moteurs. La spécialité est toujours dans la réponse et le score peut être vide. Tu peux donc afficher la spécialité et montrer le score seulement quand il est disponible.

## 2:30 · Carte 4 · Guidage sourcé

*Ouvre **Public health guidance**, choisis **Source passage** et saisis `kifach nakhod rdv f sbitar 3omomi?`. Montre le passage Mawiidi et son lien.*

Dans ce deuxième parcours, je demande comment prendre rendez-vous dans un hôpital public. J’ai préparé un corpus de passages sur des sujets comme les rendez-vous, l’AMO et les réclamations. Chaque passage a un identifiant et un lien vers sa source.

Le backend compare des groupes de caractères entre la question et les passages. Il garde jusqu’à trois passages pertinents. Ici, le premier correspond à Mawiidi, et l’interface me montre le passage avec son lien.

Il y a aussi un mode génératif. Dans ce mode, le backend transmet la question et les passages retenus au modèle configuré. Il vérifie ensuite que les passages cités font bien partie de ceux qu’il a transmis. Le lecteur peut ouvrir les liens pour vérifier le contenu de la réponse.

*Essaie `How do I replace a bicycle chain?` et montre l’abstention.*

Avec cette question sur un vélo, aucun passage ne correspond suffisamment. Le service indique qu’il manque d’informations pour répondre.

## 3:50 · Carte 5 · Données et entraînement

*Suis la carte de MedQA-MA vers les fichiers modèles.*

Pour entraîner le classifieur de spécialité, je suis parti de MedQA-MA, que j’ai complété avec des exemples synthétiques. J’ai nettoyé et dédupliqué les données, puis je les ai réparties en trois jeux pour l’entraînement, la validation et le test.

J’ai comparé des modèles basés sur TF-IDF à un Transformer. Pour sélectionner les modèles, j’ai utilisé le macro-F1 sur le jeu de validation. Cette mesure donne le même poids à chaque spécialité. Le jeu de test sert ensuite à évaluer les modèles retenus. Quand l’API démarre, elle utilise les fichiers déjà entraînés.

## 4:35 · Carte 6 · Intégration

*Affiche la carte, puis dans `/docs`, ouvre `POST /predict` et clique sur **Try it out**. Exécute la requête de la carte 2.*

Pour l’intégrer à ton projet, tu peux garder ton interface et appeler le backend en HTTP. Voilà une requête complète. J’envoie un JSON avec le champ « message » à la route « predict ». Le JSON de réponse contient la spécialité, l’urgence et les symptômes. Dans ton interface, tu choisis comment présenter ces champs.

*Pointe les champs dans la réponse, puis montre la route `POST /guidance`.*

Si tu veux proposer des réponses sur les services de santé, tu appelles « guidance » avec le champ « question ». Tu peux commencer avec le mode extractif, qui fonctionne sans clé. Il renvoie le texte du passage et les références à afficher.

Le plus simple pour commencer, c’est de reproduire dans ton projet l’appel que je viens de faire. Le même écran te donne le format des entrées et des réponses des deux routes.
