import chromadb
from pypdf import PdfReader
import google.generativeai as genai
from dotenv import load_dotenv
import os
load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
chromadb_client = chromadb.Client()
def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
jds=["C:\\Users\\kvr48\\Downloads\\5_job_description_pdfs\\01_Software_Developer_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_job_description_pdfs\\02_Data_Analyst_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_job_description_pdfs\\03_Digital_Marketing_Executive_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_job_description_pdfs\\04_HR_Executive_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_job_description_pdfs\\05_Financial_Analyst_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_more_related_job_description_pdfs\\06_Frontend_Developer_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_more_related_job_description_pdfs\\07_Business_Intelligence_Analyst_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_more_related_job_description_pdfs\\08_Performance_Marketing_Specialist_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_more_related_job_description_pdfs\\09_Talent_Acquisition_Specialist_Job_Description.pdf",
     "C:\\Users\\kvr48\\Downloads\\5_more_related_job_description_pdfs\\10_FP_and_A_Analyst_Job_Description.pdf"]
full_txt=""
for pdf in jds:
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    full_txt += text
    print(text)

chunks = chunk_text(full_txt)
collection=chromadb_client.create_collection("job_descriptions")
collection.add(documents=chunks,
    metadatas=[{"source": f"chunk_{i}"} for i in range(len(chunks))],
    ids=[f"chunk_{i}" for i in range(len(chunks))])

user_question=input("Please enter your question: ")
results = collection.query(
    query_texts=[user_question],
    n_results=3
)
context = "\n\n".join(
    f"Source: {meta['source']}\nContent: {doc}"
    for doc, meta in zip(results['documents'][0], results['metadatas'][0])
)
prompt=f"Answer the following question based on the context provided. If the answer is not contained within the context, say 'I don't know'.\n\nContext:\n{context}\n\nQuestion: {user_question}\nAnswer:"  
model = genai.GenerativeModel("gemini-3.8-flash")
response = model.generate_content(prompt)

print(response.text)
print(response)              # full object
print(response.candidates)   # alternative completions, safety ratings, etc.
print(response.usage_metadata)  # token counts