import re

STOPWORDS = {
    "what", "is", "the", "of", "in", "for", "a", "an", "and",
    "to", "was", "were", "are", "how", "much", "did", "does",
    "by", "at", "as", "or", "on", "with", "from", "that", "this",
    "which", "during", "between", "has", "have", "had", "be",
    "its", "it", "than", "per", "not", "no", "change", "value"
}

def text_search(query: str, context: str) -> str:
    try:
        cleaned = re.sub(r'[^a-z0-9\s]', '', query.lower())
    

        keywords = [word for word in cleaned.split() if word not in STOPWORDS and len(word)>1]

        if not keywords:
                return "Error: No meaningful keywords found in query."
    
        sentences = context.split('.')
    
        scored_context = []
        for sentence in sentences:
            sentence_text = sentence.lower()
            score = sum(sentence_text.count(kw) for kw in keywords)
            if score > 0:
             scored_context.append((score, sentence))

        if not scored_context:
            return f"Error: No matching text found for query '{query}'."

        scored_context.sort(key=lambda x: x[0], reverse=True)
        scored_context = scored_context[:3]
        return "\n".join([text for _, text in scored_context])

    except Exception as e:
        return f"Error in text_search: {str(e)}"     

