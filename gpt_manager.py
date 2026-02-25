#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
from dotenv import load_dotenv
from google import genai

# Load the .env file so os.environ can see it
load_dotenv()

# 1. Initialize the client
# It's best practice to set your API key as an environment variable
# If you haven't done that, you can replace os.environ.get(...) with "your-api-key-here"
api_key_value = os.environ.get("API_KEY")

client = genai.Client(api_key=api_key_value)

def gpt_manager():
    print("AI Chat Initialized. Type 'exit' or 'quit' to stop.")
    
    while True:
        # 2. Take user input
        user_input = input("\nYou: ")
        
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break

        try:
            response_stream = client.models.generate_content_stream(
                model="gemini-2.5-flash", # Use a stable model name
                contents=user_input      
            )

            print("\nAI: ", end="", flush=True)
            for chunk in response_stream:
                print(chunk.text, end="", flush=True)
            print() # New line after the full response is done

        except Exception as e:
            if "429" in str(e):
                print("\n[Quota Error]: You're sending requests too fast for the free tier.")
                print("Please wait about 30 seconds and try again.")
            else:
                print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    gpt_manager()