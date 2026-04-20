import re

STOPWORDS = {
    "what", "is", "the", "of", "in", "for", "a", "an", "and",
    "to", "was", "were", "are", "how", "much", "did", "does",
    "by", "at", "as", "or", "on", "with", "from", "that", "this",
    "which", "during", "between", "has", "have", "had", "be",
    "its", "it", "than", "per", "not", "no", "change", "value"
}

def table_lookup(query: str, table: list) -> str:
    """Searches the financial table for rows matching the query keywords.
    Use this to find specific financial metrics and their values."""
    try:
        # Step 1: Clean query — lowercase, remove punctuation, remove stopwords
        cleaned = re.sub(r'[^a-z0-9\s]', '', query.lower())
        keywords = [
            word for word in cleaned.split()
            if word not in STOPWORDS and len(word) > 1
        ]

        if not keywords:
            return "Error: No meaningful keywords found in query."

        # Step 2: Score each row
        scored_rows = []
        for row in table:
            row_text = str(row[1]).lower()
            score = sum(row_text.count(kw) for kw in keywords)
            if score > 0:
                scored_rows.append((score, str(row[1])))

        # Step 3: Return error if nothing matched
        if not scored_rows:
            return f"Error: No matching rows found for query '{query}'."

        # Step 4: Sort by score, return as string
        scored_rows.sort(key=lambda x: x[0], reverse=True)
        return "\n".join([text for _, text in scored_rows])

    except Exception as e:
        return f"Error in table_lookup: {str(e)}"