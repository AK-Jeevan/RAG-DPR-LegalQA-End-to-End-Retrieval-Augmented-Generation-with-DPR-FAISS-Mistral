""" 
===================

This script implements a simple *Retrieval-Augmented Generation* (RAG)
pipeline using the Dense Passage Retriever (DPR) models from the
sentence-transformers library and a small cross-encoder reranker. It
is written in plain, easy-to-understand Python and includes detailed
comments at every step.

The goal is to load text from a PDF file, break it into manageable
chunks, embed those chunks, store them in a FAISS vector index, and
then answer user questions by retrieving and reranking relevant chunks.
A pretrained causal language model (Mistral 7B Instruct) is used to
format a final answer based on the retrieved context. The pipeline is
intended for simple legal-assistant style queries where the answer
should come strictly from the provided documents.

How it works (high level):
1. **Load PDF** and extract all text.
2. **Chunk** the text so that passages are a fixed size with some overlap.
3. **Embed** passages with DPR context encoder and build a FAISS index.
4. **Retrieve** candidate passages given a query using DPR question encoder.
5. **Rerank** the retrieved candidates using a cross-encoder.
6. **Augment** a prompt that includes the top passages and the user query.
7. **Generate** a final answer using a causal LM.
8. **Run** a simple demo query at the bottom.

All functions and steps are documented below with simple words.
"""

# --- imports ----------------------------------------------------------------
# pdf reader to convert a PDF file to text
from pypdf import PdfReader

# transformer models used for encoding and reranking
from sentence_transformers import CrossEncoder, SentenceTransformer

# faiss is used for fast vector search
import faiss
import torch

# language model for answer generation
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------------------------------------------------------------------
# helper functions
# ----------------------------------------------------------------------------

def load_pdf(path):
    """Read a PDF file and return its full text.

    We open the file with PdfReader and loop over every page. The text
    from each page is added to a single string separated by newlines.

    Args:
        path (str): filesystem path to a PDF file

    Returns:
        str: all text extracted from the PDF
    """
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        # extract_text sometimes returns None if page is blank
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


# load the document once at startup
document_text = load_pdf("constitution.pdf")


def chunk_text(text, chunk_size=400, overlap=50):
    """Split a long string into fixed-size pieces with some overlap.

    We slide a window of length *chunk_size* over the text. Each new
    chunk starts *chunk_size - overlap* characters after the previous one.
    This overlap helps ensure that a relevant sentence isn't cut off
    between two chunks, at the cost of a little duplication.

    Args:
        text (str): the full document text
        chunk_size (int): how many characters each piece should contain
        overlap (int): how many characters each piece should share
            with the previous piece

    Returns:
        list[str]: list of substring chunks extracted from the text
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


# break our document into pieces we can embed
chunks = chunk_text(document_text)

# ----------------------------------------------------------------------------
# build embedding models and search index
# ----------------------------------------------------------------------------

# The DPR models come in pairs: a question encoder and a context encoder.
# We use the context encoder to embed the document chunks and the question
# encoder later when we process a query.
dpr_model = SentenceTransformer("facebook-dpr-question_encoder-single-nq-base")
passage_model = SentenceTransformer("facebook-dpr-ctx_encoder-single-nq-base")

# encode all of our chunks at once; the output is a 2-d tensor:
#   [number_of_chunks, embedding_dimension]
passage_embeddings = passage_model.encode(chunks, convert_to_tensor=True)

# setup a FAISS index that supports inner-product similarity search.
# FAISS works with numpy arrays, so we move to CPU and detach the float
# tensor before handing it over.
dimension = passage_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # use inner product as similarity
index.add(passage_embeddings.cpu().detach().numpy())


# retrieval function --------------------------------------------------------

def retrieve(query, top_k=20):
    """Return the top-k document chunks most similar to *query*.

    We encode the query text with the DPR question encoder and then
    search the FAISS index. The index returns a list of indices into the
    *chunks* list along with similarity scores.

    Args:
        query (str): the user question or query text
        top_k (int): how many candidate chunks to return

    Returns:
        list[(str, float)]: a list of (chunk_text, score) pairs sorted
            by descending score
    """
    query_embedding = dpr_model.encode([query])
    scores, indices = index.search(query_embedding, top_k)
    return [(chunks[i], scores[0][j]) for j, i in enumerate(indices[0])]


# reranking -----------------------------------------------------------------

# our cross-encoder takes a (query, passage) pair and returns a score
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, retrieved_docs, top_n=5):
    """Use a cross-encoder model to sort retrieved documents by relevance.

    The cross-encoder sees both the query and the passage together and
    can give a finer-grained estimate of relevance than just using the
    separate DPR embeddings.

    Args:
        query (str): the original user question
        retrieved_docs (list[(str, float)]): output of :func:`retrieve`
        top_n (int): how many final passages to return

    Returns:
        list[str]: the text of the top *top_n* passages after reranking
    """
    # prepare input for the cross-encoder: a list of (query, passage)
    pairs = [(query, doc[0]) for doc in retrieved_docs]
    scores = reranker.predict(pairs)

    # sort by the new scores and keep only the passage text
    ranked = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
    return [doc[0][0] for doc in ranked[:top_n]]


# prompt construction -------------------------------------------------------

def build_prompt(query, contexts):
    """Create a single string prompt that ships query + retrieved contexts

    The language model expects a prompt that contains the user's question
    and all of the relevant document snippets. We label each snippet so the
    LM can distinguish them.
    """
    formatted_context = ""
    for i, ctx in enumerate(contexts):
        formatted_context += f"[Document {i+1}]\n{ctx}\n\n"

    prompt = f"""
You are a legal assistant.
Answer strictly using the provided documents.
If the answer is not contained, say "I don't know".

User Question:
{query}

Retrieved Documents:
{formatted_context}

Answer:
"""
    return prompt


# language model setup ------------------------------------------------------

# we load the tokenizer and model that we'll use to actually generate the
# final answer text.  Mistral-7B-Instruct is a moderately sized model that
# is good at following instructions.
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.1",
    torch_dtype=torch.float16,
    device_map="auto"  # put weights on GPU if available
)

def generate_answer(prompt):
    """Run the LM to produce text given a prompt string.

    We move the inputs to the same device as the model (often a GPU)
    and then call ``model.generate`` with some decoding parameters.
    A low temperature and moderately high top-p keep the outputs
    focused and factual, which is important for a RAG setup.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.2,  # low temperature for factual RAG
        top_p=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# orchestration -------------------------------------------------------------

def rag_pipeline(query):
    """Top-level function that runs the entire RAG process.

    It retrieves and reranks passages, builds the prompt, and finally
    generates an answer with the LM.  The return value is just the
    generated string.
    """
    retrieved = retrieve(query, top_k=20)
    reranked = rerank(query, retrieved, top_n=5)
    prompt = build_prompt(query, reranked)
    answer = generate_answer(prompt)
    return answer


# simple demo run when this script is executed directly
if __name__ == "__main__":
    response = rag_pipeline("What does Article 21 protect?")
    print(response)
