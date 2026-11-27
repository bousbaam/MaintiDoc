from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool


def build_agent(search_text, search_images, fuse, answer):
    """Run both read-only retrieval tools before producing a grounded answer."""
    text_tool = StructuredTool.from_function(
        search_text, name="recherche_texte", description="Cherche passages et tableaux."
    )
    image_tool = StructuredTool.from_function(
        search_images, name="recherche_images", description="Cherche les figures avec CLIP."
    )

    def answer_question(question: str):
        query = {"question": question}
        hits = fuse([text_tool.invoke(query), image_tool.invoke(query)])
        return answer(question, hits)

    return RunnableLambda(answer_question)
