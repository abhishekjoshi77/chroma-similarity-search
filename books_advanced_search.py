from __future__ import annotations

import os
import logging

os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
os.environ["CHROMA_TELEMETRY_IMPL"] = "chromadb.telemetry.product.null.NullTelemetry"
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").propagate = False

import chromadb
from chromadb.config import Settings
from embedding_provider import get_embedding_function


ef = get_embedding_function()
client = chromadb.Client(Settings(anonymized_telemetry=False))
collection_name = "books_collection"


def perform_advanced_search(collection) -> None:
    print("=== Similarity Search ===")
    query_text = "magical fantasy adventure"
    results = collection.query(query_texts=[query_text], n_results=3)
    print(f"Query: '{query_text}'")
    for i, (doc_id, distance) in enumerate(
        zip(results["ids"][0], results["distances"][0]), start=1
    ):
        metadata = results["metadatas"][0][i - 1]
        print(
            f"  {i}. {metadata['title']} ({doc_id}) - "
            f"{metadata['genre']} - Distance: {distance:.4f}"
        )

    print("\n=== Metadata Filtering ===")
    genre_results = collection.get(where={"genre": {"$in": ["Fantasy", "Science Fiction"]}})
    print(
        "Books in Fantasy or Science Fiction: "
        f"{len(genre_results['ids'])}"
    )
    for i, _ in enumerate(genre_results["ids"]):
        md = genre_results["metadatas"][i]
        print(f"  - {md['title']} ({md['genre']}, rating={md['rating']})")

    rating_results = collection.get(where={"rating": {"$gte": 4.0}})
    print(f"\nBooks with rating >= 4.0: {len(rating_results['ids'])}")
    for i, _ in enumerate(rating_results["ids"]):
        md = rating_results["metadatas"][i]
        print(f"  - {md['title']} ({md['rating']})")

    print("\n=== Combined Search ===")
    query_text = "resistance against oppressive society"
    combined = collection.query(
        query_texts=[query_text],
        n_results=3,
        where={"$and": [{"genre": "Dystopian"}, {"rating": {"$gte": 4.0}}]},
    )
    print(f"Query: '{query_text}' with filter genre=Dystopian, rating>=4.0")
    for i, (doc_id, distance) in enumerate(
        zip(combined["ids"][0], combined["distances"][0]), start=1
    ):
        md = combined["metadatas"][0][i - 1]
        print(
            f"  {i}. {md['title']} ({doc_id}) - "
            f"{md['genre']} ({md['year']}) - Distance: {distance:.4f}"
        )


def main() -> None:
    books = [
        {
            "id": "book_1",
            "title": "The Great Gatsby",
            "author": "F. Scott Fitzgerald",
            "genre": "Classic",
            "year": 1925,
            "rating": 4.1,
            "pages": 180,
            "description": "A tragic tale of wealth, love, and the American Dream in the Jazz Age",
            "themes": "wealth, corruption, American Dream, social class",
            "setting": "New York, 1920s",
        },
        {
            "id": "book_2",
            "title": "To Kill a Mockingbird",
            "author": "Harper Lee",
            "genre": "Classic",
            "year": 1960,
            "rating": 4.3,
            "pages": 376,
            "description": "A powerful story of racial injustice and moral growth in the American South",
            "themes": "racism, justice, moral courage, childhood innocence",
            "setting": "Alabama, 1930s",
        },
        {
            "id": "book_3",
            "title": "1984",
            "author": "George Orwell",
            "genre": "Dystopian",
            "year": 1949,
            "rating": 4.4,
            "pages": 328,
            "description": "A chilling vision of totalitarian control and surveillance society",
            "themes": "totalitarianism, surveillance, freedom, truth",
            "setting": "Oceania, dystopian future",
        },
        {
            "id": "book_4",
            "title": "Harry Potter and the Philosopher's Stone",
            "author": "J.K. Rowling",
            "genre": "Fantasy",
            "year": 1997,
            "rating": 4.5,
            "pages": 223,
            "description": "A young wizard discovers his magical heritage and battles dark forces",
            "themes": "friendship, courage, magic, good vs evil",
            "setting": "England, magical world",
        },
        {
            "id": "book_5",
            "title": "The Lord of the Rings",
            "author": "J.R.R. Tolkien",
            "genre": "Fantasy",
            "year": 1954,
            "rating": 4.5,
            "pages": 1216,
            "description": "An epic fantasy quest to destroy a powerful ring and save Middle-earth",
            "themes": "heroism, friendship, good vs evil, power corruption",
            "setting": "Middle-earth, fantasy realm",
        },
        {
            "id": "book_6",
            "title": "The Hitchhiker's Guide to the Galaxy",
            "author": "Douglas Adams",
            "genre": "Science Fiction",
            "year": 1979,
            "rating": 4.2,
            "pages": 224,
            "description": "A humorous space adventure following Arthur Dent across the galaxy",
            "themes": "absurdity, technology, existence, humor",
            "setting": "Space, various planets",
        },
        {
            "id": "book_7",
            "title": "Dune",
            "author": "Frank Herbert",
            "genre": "Science Fiction",
            "year": 1965,
            "rating": 4.3,
            "pages": 688,
            "description": "A complex tale of politics, religion, and ecology on a desert planet",
            "themes": "power, ecology, religion, politics",
            "setting": "Arrakis, distant future",
        },
        {
            "id": "book_8",
            "title": "The Hunger Games",
            "author": "Suzanne Collins",
            "genre": "Dystopian",
            "year": 2008,
            "rating": 4.2,
            "pages": 374,
            "description": "A teenage girl fights for survival in a brutal televised competition",
            "themes": "survival, oppression, sacrifice, rebellion",
            "setting": "Panem, dystopian future",
        },
    ]

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "A collection for advanced book search"},
        embedding_function=ef,
    )

    documents = []
    for book in books:
        doc = f"{book['title']} by {book['author']}. {book['description']}. "
        doc += f"Themes: {book['themes']}. Setting: {book['setting']}."
        documents.append(doc)

    collection.add(
        ids=[book["id"] for book in books],
        documents=documents,
        metadatas=[
            {
                "title": book["title"],
                "author": book["author"],
                "genre": book["genre"],
                "year": book["year"],
                "rating": book["rating"],
                "pages": book["pages"],
                "setting": book["setting"],
            }
            for book in books
        ],
    )

    print(f"Collection created: {collection.name}")
    print(f"Number of books loaded: {len(books)}")
    perform_advanced_search(collection)


if __name__ == "__main__":
    main()
