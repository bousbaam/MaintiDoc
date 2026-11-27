# MaintiDoc — Partie I

Prototype local de question-réponse documentaire multimodale. Le code et les instructions d’installation figurent dans le README. La note technique détaille l’architecture et le protocole de vérification.

## Résultats vérifiés

- Six tests automatisés couvrent notamment la fusion, l’abstention, la provenance des citations et l’appel des deux outils LangChain.
- L’extraction a été essayée sur le PDF pédagogique. PostgreSQL/PGVector, la recherche MiniLM et CLIP, la génération textuelle Qwen et le démarrage Streamlit ont été validés séparément.
- Sur une figure du PDF pédagogique, CLIP a proposé la catégorie « schéma technique ».

## Démonstration

Après le démarrage décrit dans le README, importer un PDF autorisé qui contient un passage, un tableau et une figure. Poser une question sur chacun des trois éléments et vérifier le nom du fichier, la page et l’extrait affichés. Poser ensuite une question hors corpus et vérifier que l’application demande une précision ou des sources supplémentaires.

La description détaillée par Qwen-VL reste à valider sur la machine de démonstration. Les essais précédents ont dépassé le délai sur le Mac M2 de 8 Go en mode CPU. Si Ollama ne renvoie pas de description, l’application indexe la catégorie visuelle indicative proposée par CLIP. La démonstration complète dans Streamlit reste à exécuter après l’installation.
