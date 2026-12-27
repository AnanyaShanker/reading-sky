# Reading Sky

Turn the books you read this year into a star map. Every star is a book, and similar stories sit closer together.

![My 2026 reading sky](sky.png)

## Make your own

You need Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reading_sky.py
```

Replace the rows in `books.csv` with your own books, then run the last line again. Your map is saved as `sky.png`.

Fill in every column. `summary` is one sentence, in your own words, about what happens in the book. The map is built from these sentences, so the more specific they are, the better it gets.

## How it works

1. **Word vectors and TF-IDF:** each summary becomes 300 numbers, and rarer words count for more.
2. **Cosine similarity:** compares every pair of books.
3. **K-means clustering:** groups the books without seeing their genres. The silhouette score picks the number of groups.
4. **Multidimensional scaling:** flattens 300 dimensions into a 2D map.
5. **Minimum spanning tree:** draws the lines that join the stars.
6. **Shannon entropy:** scores how evenly you read across genres.

## Limits

The code reads one-sentence summaries, not the full books, and a year of reading is a small dataset. Treat the map as a fun picture, not a scientific result. Page counts change between editions.

## License

Copyright (c) 2026 Ananya Shanker. The code is released under the [MIT License](LICENSE): you can use and change it as long as you keep the copyright notice.
