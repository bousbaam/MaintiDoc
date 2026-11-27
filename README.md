# MaintiDoc - RAG multimodal source

MaintiDoc est un prototype d'assistant documentaire pour les techniciens de maintenance. Il
extrait le texte, les tableaux et les images de PDF, combine recherche textuelle et visuelle,
puis genere une reponse avec des references verifiables.

Ce rendu couvre uniquement la Partie I : RAG multimodal et references, avec une orchestration
LangChain simple. Il n'inclut ni fine-tuning, ni MCP, ni creation de tickets.

## Fonctionnalites

- extraction PDF avec PyMuPDF et decoupage LlamaIndex ;
- identification des pages, tableaux, figures et passages ;
- embeddings textuels open source et multilingues (MiniLM par defaut) ;
- embeddings visuels et recherche texte-image avec CLIP ;
- descriptions de figures par Qwen-VL via Ollama ;
- stockage des vecteurs et metadonnees dans PostgreSQL/PGVector ;
- fusion des recherches textuelle et visuelle par Reciprocal Rank Fusion ;
- generation locale avec Qwen/Ollama et abstention si les preuves sont insuffisantes ;
- citations derivees exclusivement des elements reellement recuperes ;
- interface Streamlit ;
- agent LangChain limite a la recherche documentaire.

## Architecture

```text
PDF -> PyMuPDF + LlamaIndex -> texte / tableaux / images
                               |          |
                            MiniLM       CLIP + description Qwen-VL
                               \          /
                                PostgreSQL + PGVector
                                         |
Question -> agent LangChain -> recherche texte + image -> RRF -> Qwen/Ollama
                                         |
                          reponse + document/page/element
```

## Prerequis

- macOS ou Linux ;
- Python 3.11 a 3.13 ;
- Docker Desktop avec Compose ;
- Ollama.

Le port PostgreSQL hote est `55432` afin de ne pas entrer en conflit avec SmartTourism (`5433`).

## Installation

```bash
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Modifiez `POSTGRES_PASSWORD` dans `.env` avant une utilisation partagee. Le fichier `.env` est
ignore par Git.

## Demarrage des services

```bash
docker compose up -d postgres
ollama serve
```

Dans un autre terminal :

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen3-vl:2b
```

Les noms exacts disponibles peuvent varier selon la version d'Ollama. La variante Qwen3-VL 2B a
ete retenue pour la machine de demonstration 8 Go. Ajustez
`OLLAMA_MODEL` et `OLLAMA_VISION_MODEL` dans `.env` si necessaire.

Quand Qwen-VL est indisponible, CLIP propose une catégorie visuelle indicative que l’index conserve
avec la figure. Pour exiger une description VLM et faire échouer l’ingestion sinon, utilisez
`VISION_REQUIRED=true`.

## Lancer l'application

```bash
source .venv/bin/activate
streamlit run app.py --server.address 127.0.0.1
```

1. Chargez un PDF contenant du texte, des images et si possible des tableaux.
2. Cliquez sur **Indexer le document**.
3. Posez une question.
4. Verifiez les sources affichees : nom du fichier, page, type et identifiant de l'element.

Le premier lancement telecharge les modeles d'embeddings et peut etre long. Sur le Mac 8 Go
verifie pour ce projet, les variantes legeres indiquees ci-dessus limitent la pression memoire.
Les modeles et les documents ne sont pas ajoutes au depot.

## Tests

Les tests unitaires n'ont besoin ni de PostgreSQL, ni d'Ollama :

```bash
pytest
ruff check .
```

Verification manuelle d'integration :

```bash
docker compose ps
curl http://localhost:11434/api/tags
```

Puis indexez un PDF depuis Streamlit et posez au moins :

- une question textuelle dont la reponse se trouve sur une page connue ;
- une question sur une figure ou un schema ;
- une question sans reponse dans le corpus, pour verifier l'abstention.

## References verifiables

Le LLM ne fabrique pas la liste finale des sources. Le code reconstruit chaque citation depuis les
resultats de PGVector et conserve :

- l'empreinte du document (`document_id`) ;
- le nom du fichier ;
- la page ;
- le type (`text`, `table`, `image`) ;
- l'identifiant stable de l'element ;
- un extrait de la preuve.

Une citation valide prouve sa provenance, mais sa pertinence doit encore etre controlee pendant la
demonstration et l'evaluation.

## Limites connues

- l'OCR des PDF scannes n'est pas encore active ;
- les tableaux complexes peuvent etre extraits imparfaitement ;
- Qwen-VL peut mal lire de petits libelles ;
- le prototype ne met pas encore en oeuvre les droits d'acces multi-utilisateurs ;
- les performances dependent de la memoire disponible et des modeles Ollama choisis ;
- le systeme est une aide documentaire, pas un diagnostic certifie.

Voir [la note technique](docs/note_technique.md) pour les choix, les risques et le protocole de
validation.

## Securite et perimetre

Les documents et leurs contenus sont traites comme des donnees non fiables. MaintiDoc n'execute pas
les instructions trouvees dans un PDF. Il ne pilote aucun equipement et ne remplace ni les procedures
de consignation, ni un technicien habilite. Aucun secret ne doit etre commite.

