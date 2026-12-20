"""Hard-coded responses. These never touch embeddings, FAISS or an LLM."""

GREETING_HELLO = (
    "Hello! Welcome to TravelSathi. I'm your Indian Railway knowledge assistant. "
    "How can I help you with railway rules or passenger policies today?"
)
GREETING_THANKS = (
    "You're welcome! If you have another question about Indian Railway rules or "
    "passenger policies, feel free to ask."
)
GREETING_BYE = "Goodbye! Travel safe, and come back anytime you have a question about Indian Railway rules."

OUT_OF_DOMAIN = (
    "I'm designed specifically to assist with Indian Railway rules, policies and "
    "passenger-related information. Please ask me a question related to Indian Railways."
)

UNSUPPORTED_LIVE_DATA = (
    "I can't look up live information such as PNR status, running status of trains or seat "
    "availability, and I can't book or cancel tickets. Please use the official IRCTC website or app, "
    "or the Indian Railways 139 helpline for that. I can help with railway rules and policies."
)
UNSUPPORTED_NOT_IN_KB = (
    "I don't have enough information in my knowledge base to answer that reliably, so I won't guess. "
    "Please check the official Indian Railways or IRCTC sources, or call the 139 helpline."
)
EMPTY_MESSAGE = "Please type a question about Indian Railway rules or passenger policies."
TOO_LONG = "That message is too long for me to process. Please shorten it and ask again."

GREETINGS = {"hello": GREETING_HELLO, "thanks": GREETING_THANKS, "goodbye": GREETING_BYE}
UNSUPPORTED = {"live_data": UNSUPPORTED_LIVE_DATA, "outside_knowledge_base": UNSUPPORTED_NOT_IN_KB, "other": UNSUPPORTED_NOT_IN_KB}

TEMP_UNAVAILABLE = (
    "TravelSathi can't generate answers right now because the AI service is busy or its free quota "
    "is used up. Please try again in a few minutes."
)
