def chunk_text(text, chunk_size=150, overlap=30):
    """
    Splits the input text into chunks of specified size with optional overlap.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The maximum size of each chunk. Default is 150 characters.
        overlap (int): The number of overlapping characters between consecutive chunks. Default is 30 characters.

    Returns:
        list: A list of text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size.")

    words = text.split()
    word_count = len(words)

    chunks = []
    start = 0

    while start < word_count:
        end = min(start + chunk_size, word_count)
        chunks.append(" ".join(words[start:end]))
        
        start += chunk_size - overlap

    return chunks

