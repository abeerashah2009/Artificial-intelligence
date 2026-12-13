FAQS = {
    "hello": "Hi there! How can I help you today?",
    "what is your name?": "I am a simple chatbot created for this lab.",
    "bye": "Goodbye! Have a great day!",
}

def simple_chatbot(user_input):
    text = user_input.strip().lower()
    if text in FAQS:
        return FAQS[text]
    else:
        return "I'm sorry, I didn't understand that."

def run_chatbot():
    print("Welcome to the Simple Chatbot! (type 'bye' to exit)")
    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            print("\nBot: Goodbye! Have a great day!")
            break
        response = simple_chatbot(user_input)
        print("Bot: " + response)
        if user_input.strip().lower() == "bye":
            break

if __name__ == "__main__":
    run_chatbot()
