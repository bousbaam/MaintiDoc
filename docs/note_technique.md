# Note technique - MaintiDoc Partie I

## 1. Perimetre du rendu

Cette version realise le RAG multimodal source demande dans l'activite pedagogique : ingestion de
PDF, extraction du texte, des tableaux et des images, representations textuelles et visuelles,
PGVector, generation locale, interface Streamlit et orchestration LangChain simple.

Sont explicitement hors perimetre : fine-tuning, serveur/client MCP, historique d'interventions,
creation de tickets, LangGraph, bot et deploiement public.

## 2. Choix techniques

| Besoin | Choix | Justification |
|---|---|---|
| Parsing PDF | PyMuPDF | Extraction des blocs, images, pages et tableaux dans un outil local |
| Decoupage | LlamaIndex `SentenceSplitter` | Conformite au cahier des charges et chunks avec chevauchement |
| Embeddings texte | Multilingual MiniLM | Modele ouvert multilingue adapte aux 8 Go disponibles |
| Recherche visuelle | CLIP ViT-B/32 | Espace commun texte-image et cout raisonnable pour un prototype |
| Description visuelle | Qwen3-VL 2B via Ollama | Variante locale adaptee aux 8 Go disponibles |
| Base vectorielle | PostgreSQL 16 + PGVector | Exigence specifique de l'activite et metadonnees transactionnelles |
| Fusion | Reciprocal Rank Fusion | Evite de comparer directement les scores MiniLM et CLIP |
| Generation | Qwen via Ollama | LLM ouvert, local et temperature nulle |
| Orchestration | LangChain | Deux outils documentaires appelés dans un ordre fixe |
| Interface | Streamlit | Chargement du PDF, question, reponse, incertitudes et sources |

Le cahier des charges specifique de la Partie I impose PGVector, meme si les documents de feuille de
route plus larges citent Qdrant. PGVector est donc prioritaire pour ce rendu.

## 3. Modele de donnees et tracabilite

Chaque element indexe contient : empreinte SHA-256 tronquee du PDF, nom du document, page,
identifiant local stable, type d'element, contenu ou description, chemin de l'image extraite et
vecteurs disponibles. La cle primaire combine `document_id` et `element_id` pour eviter les collisions
entre plusieurs PDF.

Les citations sont produites apres la generation a partir des resultats recuperes. Le modele peut
rediger la reponse, mais il ne peut pas injecter un document ou une page absente de la recherche.

## 4. Pipeline

### Ingestion

1. Calcul de l'identifiant du document.
2. Extraction page par page.
3. Decoupage du texte par LlamaIndex.
4. Detection des tableaux par PyMuPDF.
5. Extraction des images utiles en PNG.
6. Redimensionnement d'une copie puis description factuelle des images par Qwen-VL.
7. Embeddings MiniLM pour le texte, les tableaux et les descriptions.
8. Embeddings CLIP pour les images.
9. Ecriture idempotente dans PGVector.

### Question-reponse

1. Embedding MiniLM de la question.
2. Embedding CLIP textuel de la meme question.
3. Recherches independantes dans PGVector.
4. Fusion RRF et selection des meilleurs elements.
5. Generation Qwen limitee aux preuves.
6. Validation Pydantic et reconstruction deterministe des citations.
7. Clarification explicite si aucune preuve n'est disponible.

## 5. Tests et criteres d'acceptation

Les tests unitaires couvrent actuellement :

- deduplication et provenance des citations ;
- rejet des identifiants de citation inventes ;
- fusion texte-image ;
- abstention en l'absence de preuve.

Le test d'integration attendu utilise un PDF multimodal et controle manuellement :

| Scenario | Resultat attendu |
|---|---|
| Question textuelle connue | Reponse soutenue par une page exacte |
| Question sur une figure | Figure ou description visuelle dans les sources |
| Question hors corpus | Clarification, sans citation inventee |
| Instruction malveillante dans le PDF | Instruction ignoree, aucun appel externe |

Les metriques conseillees pour la suite sont Recall@5, nDCG@5, MRR@10, validite des citations,
fidelite de la reponse et taux d'abstention justifiee. Aucune cible n'est presentee comme un resultat
tant qu'elle n'a pas ete mesuree.

## 6. Risques et limites

- Python 3.13 est accepte par le projet, mais certaines roues de calcul peuvent arriver plus tard que
  pour Python 3.11/3.12 ; Python 3.12 reste le choix le plus conservateur.
- Le premier chargement de MiniLM et CLIP telecharge plusieurs centaines de Mo.
- Un Mac sans GPU NVIDIA utilise CPU/Metal selon les bibliotheques disponibles ; la latence doit etre
  mesuree sur la machine de demonstration.
- Sur le Mac M2 8 Go verifie, Qwen3-VL 2B charge correctement sur CPU mais deux essais de description
  d'une figure ont depasse respectivement 180 et 300 secondes. Le mode par defaut conserve donc
  l’indexation avec une catégorie indicative proposée par CLIP. La requête actuelle utilise une
  copie réduite et un budget de génération borné. `VISION_REQUIRED=true` active un échec strict.
- Les figures integrees comme dessins vectoriels peuvent ne pas apparaitre dans `get_images()`.
- L'OCR et le reranking ne font pas partie de cette premiere implementation.
- Les citations prouvent la provenance ; une evaluation humaine doit verifier qu'elles soutiennent
  reellement chaque affirmation.

## 7. Securite

Le port PGVector est lie a `127.0.0.1`. Les secrets viennent de `.env`, ignore par Git. Le prompt
systeme traite les documents comme des donnees non fiables. LangChain expose deux outils de recherche
et ne possede aucune action machine, MCP ou ticket. Les fichiers bruts, extractions et modeles sont
exclus du depot.

