# ❤️ Chatbot de l'Amour

Ce projet est un chatbot spécialisé dans les relations amoureuses, capable de répondre à des questions en se basant sur une base de connaissances privée constituée de documents PDF.

## 🎯 Objectif

L'objectif est de fournir un assistant conversationnel expert sur le thème de l'amour et des relations. Contrairement à un chatbot classique qui puise ses connaissances sur l'ensemble d'Internet, celui-ci limite ses réponses aux informations contenues dans les documents fournis, garantissant ainsi des réponses ciblées et pertinentes.

## 🛠️ Fonctionnement Technique

Le chatbot repose sur une architecture de **Retrieval-Augmented Generation (RAG)**.

1.  **Indexation des Connaissances** : Les documents PDF sont chargés, découpés en petits morceaux (chunks) et transformés en vecteurs numériques (embeddings) à l'aide du modèle `text-embedding-004` de Google. Ces vecteurs sont ensuite stockés dans une base de données vectorielle **ChromaDB**.

2.  **Interrogation (Retrieval)** : Lorsqu'un utilisateur pose une question, le système convertit également cette question en vecteur et recherche les morceaux de texte les plus similaires dans la base de données ChromaDB.

3.  **Génération de Réponse (Augmented Generation)** : Les morceaux de texte pertinents (le "contexte") et la question de l'utilisateur sont envoyés au grand modèle de langage (LLM) **Google Gemini (`gemini-1.5-flash`)**. Le modèle génère alors une réponse cohérente en se basant *uniquement* sur le contexte fourni.

![RAG](images/RAG.jpg)

### Structure du Projet

-   `app.py`: Contient l'interface utilisateur du chatbot, développée avec **Streamlit**.
-   `chatbot.py`: Contient la logique principale du chatbot (la classe `Chatbot`), orchestrée avec le framework **LangChain**.
-   `add_data.py`: Un script utilitaire pour ajouter de nouveaux documents PDF à la base de données vectorielle existante.
-   `requirements.txt`: Liste des dépendances Python du projet.
-   `Docs/`: Le dossier où placer les fichiers PDF qui serviront de base de connaissances.
-   `tem/chroma/`: Le dossier où la base de données ChromaDB est stockée.

## 🚀 Comment l'utiliser

### 1. Prérequis

-   Python 3.8+
-   Une clé d'API Google Gemini, à placer dans un fichier `.env` à la racine du projet :
    ```
    GEMINI_API_KEY="VOTRE_CLE_API_ICI"
    ```

### 2. Installation

Clonez le projet et installez les dépendances :

```bash
pip install -r requirements.txt
```

### 3. Ajout de documents

Placez vos fichiers PDF dans le dossier `Docs/`. Ensuite, exécutez le script suivant pour créer ou mettre à jour la base de données vectorielle :

```bash
python add_data.py Docs
```

### 4. Lancer le Chatbot

Une fois la base de données créée, lancez l'application Streamlit :

```bash
streamlit run app.py
```

L'application s'ouvrira dans votre navigateur et vous pourrez commencer à discuter avec le chatbot.
