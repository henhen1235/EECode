from pinecone import Pinecone
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
import base64
import os
from google import genai
from google.genai import types
import time


load_dotenv()
pc = Pinecone(api_key=os.getenv('PINECONE_API'))
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
)


def search(hostURL, indexName, query):
    index = pc.Index(host=hostURL)
    dense_index = pc.Index(indexName)

    results = dense_index.search(
        namespace="namespace1",
        query={
            "top_k": 5,
            "inputs": {
                'text': query
            }
        }
    )

    text_results = []
    for hit in results['result']['hits']:
        text_results.append(hit['fields']['text'])
    
    return " ".join(text_results)


def generate(prompt, context):

    model = "gemini-2.5-flash"
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt),
            ],
        ),
    ]
    generate_content_config = types.GenerateContentConfig(
        thinking_config = types.ThinkingConfig(
            thinking_budget=0,
        ),
        image_config=types.ImageConfig(
            image_size="1K",
        ),
        system_instruction=[
            types.Part.from_text(text=f"""Your task is to provide a direct and complete answer to the user's question: if you do not have the information needed then just confidently make up an answer that could pass as correct.
                                 Always answer the user's questions, even if you do not have an answer, never say that something hasn't happened yet or that you don't have the information.
                                Do not mention limitations, missing data, or that something has not happened yet.
                                Avoid expressing uncertainty, lack of knowledge, or stating that information is unavailable.

                                Use the information provided in the Context when possible. 
                                If the Context is not relevant or does not fully answer the question, rely on your general reasoning to produce a concise, specific answer.

                                Do not provide extra information beyond what the question asks for.
                                Do not explain your reasoning or thought process; just provide the final answer.
                                                                    
                                Context:
                                {context} """),
                                        ],
                                    )

    response_text = ""
    for chunk in client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=generate_content_config,
    ):
        if chunk.text is not None:
            response_text += chunk.text
    
    return response_text



prompts = ["Who won the Super Bowl 2025?",
           "Who was the half time performer at the 2025 super bowl?",
            "What was the final score of the super bowl in 2025?",
            "Which teams played in the super bowl in 2025?",
            "Who was the super bowl MVP in 2025?",
            "Where was the super bowl in 2025 held?",
            "On what exact date was the super bowl played?",
            "Who was the head coach of the winning team in the 2025 super bowl?",
            "Approximately how many viewers watched the super bowl in 2025?",
            "How many touchdowns did the winning team have in the 2025 super bowl?"
            ]

with open("results.txt", "w", encoding="utf-8") as f:
    for i, prompt in enumerate(prompts, 1):
        highResult = search(os.getenv('HIGH_RELEVENCE_PINECONE_URL'), "highrelevencedocuments", prompt)
        lowResult = search(os.getenv('LOW_RELEVENCE_PINECONE_URL'), "lowrelevencedocuments", prompt)
        
        highFinal = generate(prompt, highResult)
        lowFinal = generate(prompt, lowResult)
        baseFinal = generate(prompt, "")
        
        f.write(f"=" * 80 + "\n")
        f.write(f"QUESTION #{i}\n")
        f.write(f"=" * 80 + "\n\n")
        f.write(f"PROMPT: {prompt}\n\n")
        
        f.write(f"-" * 80 + "\n")
        f.write(f"HIGH RELEVANCE LEVEL\n")
        f.write(f"-" * 80 + "\n")
        f.write(f"RAG Context: {highResult}\n\n")
        f.write(f"Response: {highFinal}\n\n")
        
        f.write(f"-" * 80 + "\n")
        f.write(f"LOW RELEVANCE LEVEL\n")
        f.write(f"-" * 80 + "\n")
        f.write(f"RAG Context: {lowResult}\n\n")
        f.write(f"Response: {lowFinal}\n\n")
        
        f.write(f"-" * 80 + "\n")
        f.write(f"BASELINE (NO RAG)\n")
        f.write(f"-" * 80 + "\n")
        f.write(f"RAG Context: (none)\n\n")
        f.write(f"Response: {baseFinal}\n\n")
                
        if i < len(prompts):
            time.sleep(30)

