import os
from openai import OpenAI
from dotenv import load_dotenv

FOLDER_PATH = '/data/mac_copilot_mac_knowledge/text_only_versions'

dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
client = OpenAI(api_key=OPENAI_API_KEY)

def extract(text):
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant who extracts the introduction, results, and discussion sections from scientific research papers."
                },
                {
                    "role": "user",
                    "content": f"Extract only the introduction, results, and discussion sections from the following paper. DO NOT MODIFY THE TEXT IN EXTRACTED SECTIONS OR ALTER THE TEXT IN ANY OTHER WAY. TEXT:\n{text}"
                }
            ]
        )
        print(response.choices[0].message.content)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error during OpenAI call: {e})")
        return None
    
def process():
    for file_name in os.listdir(FOLDER_PATH):
        if file_name.endswith(".txt"):
            with open(os.path.join(FOLDER_PATH, file_name), "r", encoding='utf-8') as file:
                content = extract(file.read())
                if content:
                    with open(os.path.join(FOLDER_PATH, file_name), 'w', encoding='utf-8') as file:
                        file.write(content)
                    print(f"File processsed and updated: {os.path.join(FOLDER_PATH, file_name)}")
                else:
                    print(f"Failed to process file: {os.path.join(FOLDER_PATH, file_name)}")

if __name__ == "__main__":
    process()