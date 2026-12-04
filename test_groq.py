
import tomllib
from groq import Groq

with open(".streamlit/secrets.toml", "rb") as file:
    secrets = tomllib.load(file)

client = Groq(api_key=secrets["GROQ_API_KEY"])

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": "You are a friendly student career guidance assistant. Explain everything in simple English. Help with AI/ML careers, placements, programming, projects and study roadmaps."
        },
        {
            "role": "user",
            "content": "Explain Artificial Intelligence in 3 simple sentences."
        }
    ],
    temperature=0.7,
    max_completion_tokens=300
)

print("\nGroq AI Response:\n")
print(response.choices[0].message.content)
