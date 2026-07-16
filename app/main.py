import sys

# Import the final generation function we just tested
from generation import answer_question

def chat_loop():
    print("\n" + "="*50)
    print("Security RAG Assistant Initialized!")
    print("Type 'exit' or 'quit' to stop.")
    print("="*50)

    while True:
        try:
            # 1. Get input from the user
            user_input = input("\n❓ Ask a question about the CIS Controls: ")
            
            # 2. Check if they want to leave
            if user_input.lower().strip() in ['exit', 'quit']:
                print("\nShutting down. Goodbye! 👋")
                sys.exit(0)
                
            if not user_input.strip():
                continue
            
            # 3. Run the RAG pipeline!
            answer = answer_question(user_input)
            
            # 4. Print the result cleanly
            print("\n" + "="*50)
            print("🎯 ANSWER:")
            print("="*50)
            print(answer)
            print("="*50)
            
        except KeyboardInterrupt:
            print("\n\nShutting down. Goodbye! 👋")
            sys.exit(0)

if __name__ == "__main__":
    chat_loop()