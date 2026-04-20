import re

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
}

def text_search(query: str, context: str) -> str:
    """Searches narrative text for sentences relevant to the query.
    Use this when the answer is in the text paragraphs, not the table."""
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

