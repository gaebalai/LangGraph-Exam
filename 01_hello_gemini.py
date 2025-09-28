from dotenv import load_dotenv
import os
load_dotenv(".env")                      # .env 로드

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

prompt = "Hello Gemini! 오늘 할 수 있는 것 중 3가지를 알려줘."
text   = llm.invoke(prompt).content
print(text)
