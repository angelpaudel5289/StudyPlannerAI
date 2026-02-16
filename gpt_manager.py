import os
from openai import OpenAI
from dotenv import load_dotenv

# Load the .env file so os.environ can see it
load_dotenv()

# 1. Initialize the client
# It's best practice to set your API key as an environment variable
# If you haven't done that, you can replace os.environ.get(...) with "your-api-key-here"
api_key_value = os.environ.get("OPENAI_API_KEY")

client = OpenAI(api_key=api_key_value)

def gpt_manager():
    print("AI Chat Initialized. Type 'exit' or 'quit' to stop.")
    
    while True:
        # 2. Take user input
        user_input = input("\nYou: ")
        
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break

        try:
            # 3. Feed input into the model
            response = client.chat.completions.create(
                model="gpt-4o",  # or "gpt-3.5-turbo"
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": user_input}
                ]
            )

            # 4. Get and return the response
            answer = response.choices[0].message.content
            print(f"\nAI: {answer}")

        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    gpt_manager()