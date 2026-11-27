# Architecture MaintiDoc Partie I

```text
                       INGESTION
PDF
 |-- texte ----> LlamaIndex chunks ----> MiniLM ------------+
 |-- tableaux --------------------------> MiniLM ------------+--> PGVector
 `-- images ----> CLIP image + Qwen-VL -> MiniLM description +

                        REQUETE
Question -> MiniLM text search -+
         -> CLIP image search --+-> RRF -> contexte -> Qwen/Ollama
                                               |          |
                                               +-> citations verifiees
                                                          |
                                                     Streamlit
```

L'agent LangChain est volontairement restreint a l'outil de recherche. Les fonctions MCP, tickets et
actions sensibles n'existent pas dans cette version.

