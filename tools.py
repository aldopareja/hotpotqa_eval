from dataclasses import dataclass
import json

import numpy as np
import openai
import polars as pl


@dataclass
class WikiDataIndex:
    """
    A dataclass that loads Wikipedia data and creates a numpy index for embeddings.
    """
    path: str = 'vector_database_wikipedia_articles_embedded.csv'
    
    def __post_init__(self):
        self.df = self._load_wiki_data()
        self.np_index = self._create_content_index()
        self.client = openai.AsyncOpenAI()
    
    def _load_wiki_data(self) -> pl.DataFrame:
        """Load and process the Wikipedia data from CSV."""
        wiki_data = pl.read_csv(self.path)
        wiki_data = wiki_data.with_columns([
            pl.col('title_vector').str.json_decode(pl.List(pl.Float32)),
            pl.col('content_vector').str.json_decode(pl.List(pl.Float32))
        ])
        return wiki_data
    
    def _create_content_index(self) -> np.ndarray:
        """Create a numpy matrix from content vectors for efficient similarity search."""
        np_index = np.array(self.df['content_vector'].to_list())
        # Raise if content vectors are not materialized as a numeric ndarray
        if getattr(np_index, 'dtype', None) is None or np_index.dtype == object or getattr(np_index.dtype, 'kind', None) == 'O':
            raise TypeError("content_vector numpy index has object dtype; expected lists of numeric values")
        return np_index

    async def topk(self, query: str, k: int) -> str:
        """
        Find the top-k most similar documents to the query embedding.
        
        Args:
            query: Query string
            k: Number of top results to return
            
        Returns:
            Concatenated text string with the top-k most similar documents
        """
        assert k<=10, "k must be less than or equal to 10"
        q_emb = await self.client.embeddings.create(
            model="text-embedding-ada-002",
            input=query
        )
        # Compute dot product between query embedding and all content vectors.
        # Embeddings are unit-normalized, so the dot product equals cosine similarity.
        cos_similarity = np.dot(self.np_index, q_emb.data[0].embedding)
        
        # Get indices of top-k most similar documents
        top_k_indices = np.argsort(cos_similarity)[-k:][::-1]

        _df = self.df[top_k_indices]

        # Join all text chunks with double newlines
        chunks_text = "\n\n".join(_df['text'].to_list())
        return chunks_text

wiki_data = WikiDataIndex('vector_database_wikipedia_articles_embedded.csv')

wiki_data_tool = {
    'type': 'function',
    'name': 'wiki_data_tool',
    'description': 'this tool is used to get the top k most similar documents in semantic similarity to the input text',
    'parameters': {
        'type': 'object',
        'properties': {
            'text': {'type': 'string'},
            'k': {'type': 'integer', 'minimum': 1, 'maximum': 10}
        },
        'required': ['text', 'k'],
        'additionalProperties': False
    }
}

class ToolNotFoundError(Exception):
    pass

async def execute_tool(name: str, arguments: str):
    if name == 'wiki_data_tool':
        args = json.loads(arguments)
        text = args['text']
        k = args['k']
        return await wiki_data.topk(text, k)
    else:
        raise ToolNotFoundError(f"Tool {name} not found")