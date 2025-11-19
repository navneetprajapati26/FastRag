from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

def get_result(query : str) -> str:
    openai_client = OpenAI()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name="coi_english",
        url="http://localhost:6333",
        embedding=embeddings,
    )

    search_results = vector_store.similarity_search(query,)

    context = "\n\n\n".join([
                               f"Page Content: {result.page_content}\nPage Number: {result.metadata['page_label']}\nFile Location: {result.metadata['source']}"
                                for result in search_results])

    SYSTEM_PROMPT = f"""
     You are a helpfull AI Assistant who answeres user query based on the available context retrieved from a PDF file along with page_contents and page number.

     You should only ans the user based on the following context and navigate the user to open the right page number to know more.

     Context:
     {context}
    """

    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {'role': "system", 'content': SYSTEM_PROMPT},
            {'role': "user", 'content': query},
        ],
    )

    return response.choices[0].message.content















